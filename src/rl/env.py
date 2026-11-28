"""Gymnasium plant with latest-target IK and rate-limited position servos.

Rendered vision/pixel observations only. Simulation only.
"""
from pathlib import Path
import math
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from .config import EnvConfig
from .rewards import compute_reward
from src.inverse_kinematics.inv_kinematics import InverseKinematics
from src.inverse_kinematics.plate_frame import PlateFrame
from src.inverse_kinematics.tilt_mapping import direction_to_normal
from src.simulation.controller import MuJoCoController
from src.simulation.collision import CollisionError
from src.simulation.ball_state import initialize_ball_state

ROBOT=Path(__file__).resolve().parents[2]/'mujoco_components/robot'

class BallPlateEnv(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':50}
    @staticmethod
    def schema(config):
        if config.mode not in ('vision','pixels'):
            raise ValueError(f'Unsupported observation mode {config.mode!r}; use vision or pixels')
        if config.observation_version==2:
            return f'v2:{config.mode}:stack{config.frame_stack}:camera{config.camera_width}x{config.camera_height}:fixed_target_pixels:no_privileged_state'
        # v3 drops the actuator-command block: on the board the accepted target
        # is not the achieved position, so that input means something different
        # in simulation. The actor sees camera rows and its own previous action.
        return f'v3:{config.mode}:stack{config.frame_stack}:camera{config.camera_width}x{config.camera_height}:fixed_target_pixels:no_actuator_state'

    def __init__(self,config=None,render_mode=None):
        self.config=config or EnvConfig()
        if render_mode not in (None,'rgb_array'):raise ValueError('Unsupported render mode')
        self.render_mode=render_mode;self.renderer=None
        self.model=mujoco.MjModel.from_xml_path(str(ROBOT/'scene.xml'))
        self.data=mujoco.MjData(self.model)
        self.ik=InverseKinematics.from_xml(ROBOT/'robot.xml')
        self.controller=MuJoCoController(self.model,self.ik)
        self.frame=PlateFrame(self.model)
        self.substeps=round(self.config.control_dt/self.model.opt.timestep)
        if self.substeps<1 or not np.isclose(self.substeps*self.model.opt.timestep,self.config.control_dt):
            raise ValueError('control_dt must be integer physics steps')
        self.action_space=spaces.Box(-1,1,(2,),dtype=np.float32)
        from .camera import CameraSensor
        self._observation_extra=5 if config.observation_version==2 else 2
        command_space=spaces.Box(-np.inf,np.inf,(self._observation_extra,),dtype=np.float32)
        if self.config.mode=='vision':
            self.observation_space=spaces.Box(-np.inf,np.inf,(self.config.frame_stack*6+self._observation_extra,),dtype=np.float32)
        elif self.config.mode=='pixels':
            self.observation_space=spaces.Dict(image=spaces.Box(0,255,(self.config.frame_stack,84,84),dtype=np.uint8),commands=command_space)
        else:
            raise ValueError(f'Unsupported observation mode {self.config.mode!r}; use vision or pixels')
        self.camera=CameraSensor(self)
        self.ball_id=self.controller.ball_geom_id
        self.radius=float(self.model.geom_size[self.ball_id,0])
        surface=self.controller.surface_id
        # Mesh hull in its compiled geom frame; do not invent box dimensions.
        from scipy.spatial import ConvexHull
        mesh=int(self.model.geom_dataid[surface])
        if self.model.geom_type[surface]!=mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError('Expected mesh plate collision surface')
        start=self.model.mesh_vertadr[mesh];count=self.model.mesh_vertnum[mesh]
        vertices=self.model.mesh_vert[start:start+count].astype(float)
        # MuJoCo recenters/rotates compiled meshes into principal axes.
        thin=int(np.argmin(np.ptp(vertices,axis=0)))
        self.surface_axes=[axis for axis in range(3) if axis!=thin]
        self.hull=ConvexHull(vertices[:,self.surface_axes]).equations
        self.margin=self.radius+.002
        self.elapsed=0.;self.done=True
        self._pending_difficulty=1.;self.difficulty=1.
        self.disturbance_mode='combined'
        self.reward_terms={}
        self.kick_count=0;self.last_kick_delta_v=np.zeros(2);self.last_kick_time=None
        self.next_kick_time=math.inf
        jid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,'ball_freejoint')
        self._ball_dof=int(self.model.jnt_dofadr[jid])
        self._ball_body=int(self.model.geom_bodyid[self.ball_id])
        self.continuous_force_accel=np.zeros(2)
        self._force_frequency=np.zeros(2);self._force_phase=np.zeros(2);self._force_rotation=np.eye(2)
        self.motor_vmax=float(config.motor_vmax_rad_s)
        self.motor_accel=float(config.motor_accel_rad_s2)

    def _sample_motor_limits(self):
        """Draw per-episode motor limits around the configured nominal values."""
        vmax=self.config.motor_vmax_rad_s
        accel=self.config.motor_accel_rad_s2
        if self.config.motor_vmax_jitter>0:
            vmax*=1.+self.np_random.uniform(-self.config.motor_vmax_jitter,self.config.motor_vmax_jitter)
        if self.config.motor_accel_jitter>0:
            accel*=1.+self.np_random.uniform(-self.config.motor_accel_jitter,self.config.motor_accel_jitter)
        self.motor_vmax=float(vmax);self.motor_accel=float(accel)
        self.controller.configure_profile(self.motor_vmax,self.motor_accel)

    def _apply_continuous_force(self):
        # A bounded two-frequency force at the ball COM, tangent to the current
        # plate plane. No teleportation, velocity overwrite or target attraction.
        amplitude=(self.config.continuous_accel*self.difficulty
                   if self.disturbance_mode in ('continuous','combined') else 0.)
        self.continuous_force_accel=amplitude/np.sqrt(2)*(
            self._force_rotation@np.sin(2*np.pi*self._force_frequency*float(self.data.time)+self._force_phase))
        _,rotation=self.frame.update(self.model,self.data)
        self.data.xfrc_applied[self._ball_body,:3]=self.model.body_mass[self._ball_body]*(rotation[:,:2]@self.continuous_force_accel)

    def set_difficulty(self,scale):
        """Apply curriculum only on the next episode reset, never mid-episode."""
        if not math.isfinite(scale)or not 0<=scale<=1:raise ValueError('Difficulty must be0..1')
        self._pending_difficulty=float(scale)

    def _schedule_kick(self):
        if self.disturbance_mode not in ('kicks','combined') or self.config.kick_delta_v*self.difficulty<=0:
            self.next_kick_time=math.inf
        else:
            self.next_kick_time=float(self.data.time)+self.np_random.uniform(self.config.kick_interval_min,self.config.kick_interval_max)

    def _kick(self):
        # Instantaneous translational impulse, not teleportation or target help.
        # Added world velocity is tangent to the CURRENT plate plane. No change
        # to angular velocity; contact/friction resolve the resulting slip.
        if self.disturbance_mode not in ('kicks','combined') or self.config.kick_delta_v*self.difficulty<=0:
            self._schedule_kick()
            return
        angle=self.np_random.uniform(0,2*np.pi)
        magnitude=self.config.kick_delta_v*self.difficulty*self.np_random.uniform(.5,1.)
        delta=magnitude*np.array([math.cos(angle),math.sin(angle)])
        _,rotation=self.frame.update(self.model,self.data)
        self.data.qvel[self._ball_dof:self._ball_dof+3]+=rotation[:,:2]@delta
        self.kick_count+=1;self.last_kick_delta_v=delta;self.last_kick_time=float(self.data.time)
        mujoco.mj_forward(self.model,self.data)
        self._schedule_kick()

    def _ball(self):
        origin,rot=self.frame.update(self.model,self.data)
        local=rot.T@(self.data.geom_xpos[self.ball_id]-origin)
        # Termination in collision geom coordinates, not guessed plate-frame bounds.
        sid=self.controller.surface_id
        gr=self.data.geom_xmat[sid].reshape(3,3)
        collision_local=gr.T@(self.data.geom_xpos[self.ball_id]-self.data.geom_xpos[sid])
        return local,rot,collision_local

    def _obs(self,xy,rot):
        if self.config.observation_version==2:
            commands=np.concatenate((self.controller.last_command/np.pi,self.previous_action)).astype(np.float32)
        else:
            commands=self.previous_action.astype(np.float32)
        if self.config.mode=='pixels':return dict(image=self.camera.pixels(),commands=commands)
        if self.config.mode=='vision':
            return np.concatenate((self.camera.vision(),commands)).astype(np.float32)
        raise ValueError(f'Unsupported observation mode {self.config.mode!r}; use vision or pixels')

    def _info(self,xy,failure=None,rejected=False):
        return dict(ball_xy_m=xy.tolist(),sim_time=float(self.data.time),
            ball_error_m=float(np.linalg.norm(xy)),ball_speed_m_s=float(np.linalg.norm(self.velocity)),
            failure=failure,ik_rejected=rejected, target_deg=np.degrees(self.target).tolist(),
            servo_command_deg=np.degrees(self.controller.last_command).tolist(),
            measured_deg=np.degrees(self.controller.measured_angles(self.data)).tolist(),
            difficulty=self.difficulty,kick_count=self.kick_count,
            disturbance_mode=self.disturbance_mode,reward_terms=self.reward_terms.copy(),
            motor_vmax_rad_s=float(self.motor_vmax),motor_accel_rad_s2=float(self.motor_accel),
            continuous_force_accel_m_s2=self.continuous_force_accel.tolist(),
            last_kick_delta_v=self.last_kick_delta_v.tolist(),last_kick_time=self.last_kick_time,
            initial_xy_m=getattr(self,'initial_xy',np.zeros(2)).tolist(),
            initial_velocity_m_s=getattr(self,'initial_velocity',np.zeros(2)).tolist())

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.difficulty=self._pending_difficulty
        # Do not consume any additional RNG draws in the legacy (mix=0) path.
        mix=self.config.disturbance_mix
        self.disturbance_mode='combined'
        if mix>0 and (mix==1 or self.np_random.random()<mix):
            self.disturbance_mode=str(self.np_random.choice(('quiet','kicks','continuous','combined')))
        self.reward_terms={}
        self.kick_count=0;self.last_kick_delta_v=np.zeros(2);self.last_kick_time=None
        mujoco.mj_resetData(self.model,self.data);mujoco.mj_forward(self.model,self.data)
        self.controller.stop(self.data)
        level=self.ik.solve((0,0,1),self.config.height,
            feasibility=lambda r:self.controller.feasibility(r,self.data))
        # Validated exact linkage initialization, followed by physical settling.
        candidate=self.controller.reconstruct(level,self.data)
        mujoco.mj_copyData(self.data,self.model,candidate)
        self.controller.last_command=level.angles.copy()
        self.data.ctrl[self.controller.actuator_ids]=level.angles
        self._sample_motor_limits()
        for _ in range(200):
            mujoco.mj_step(self.model,self.data)
            mujoco.mj_forward(self.model,self.data)
            self.controller.monitor(self.data)
        self.data.time=0.
        angle=self.np_random.uniform(0,2*np.pi)
        r=self.config.initial_radius*self.difficulty*math.sqrt(self.np_random.random())
        xy=r*np.array([math.cos(angle),math.sin(angle)])
        angle=self.np_random.uniform(0,2*np.pi)
        v=self.np_random.uniform(0,self.config.max_initial_speed*self.difficulty)*np.array([math.cos(angle),math.sin(angle)])
        # Clear free-ball velocities/spin before placing it.
        jid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,'ball_freejoint')
        adr=self.model.jnt_dofadr[jid];self.data.qvel[adr:adr+6]=0
        # Reject resets outside the actual collision hull, not a guessed disk.
        for attempt in range(1000):
            initialize_ball_state(self.model,self.data,self.frame,xy,v)
            _,_,collision=self._ball()
            if np.all(self.hull[:,:2]@collision[self.surface_axes]+self.hull[:,2]<=-self.margin):break
            angle=self.np_random.uniform(0,2*np.pi)
            r=self.config.initial_radius*self.difficulty*math.sqrt(self.np_random.random())
            xy=r*np.array([math.cos(angle),math.sin(angle)])
        else:raise ValueError('Cannot sample a valid ball start inside plate hull')
        self.initial_xy=xy.copy();self.initial_velocity=v.copy()
        self.continuous_force_accel=np.zeros(2)
        if self.config.continuous_accel>0 and self.disturbance_mode in ('continuous','combined'):
            self._force_frequency=self.np_random.uniform(self.config.continuous_frequency_min,self.config.continuous_frequency_max,2)
            self._force_phase=self.np_random.uniform(0,2*np.pi,2)
            theta=self.np_random.uniform(0,2*np.pi)
            self._force_rotation=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
        self._schedule_kick()
        self.target=level.angles.copy();self.previous_action=np.zeros(2)
        self.velocity=v.copy();self.elapsed=0.;self.done=False
        local,rot,_=self._ball();self.last_xy=local[:2].copy()
        if self.camera is not None:
            self.camera.reset();self.camera.capture()
            self.next_camera_time=1/self.config.camera_hz
        return self._obs(local[:2],rot),self._info(local[:2])

    def step(self,action):
        if self.done:raise RuntimeError('Reset required before stepping')
        action=np.asarray(action,dtype=float)
        if action.shape!=(2,) or not np.all(np.isfinite(action)):raise ValueError('Expected finite action2')
        action=np.clip(action,-1,1);action=action/max(1.,np.linalg.norm(action))
        magnitude=float(np.linalg.norm(action));rejected=False
        normal=(0,0,1) if magnitude==0 else direction_to_normal(action,math.radians(self.config.max_tilt_deg)*magnitude)
        old_target=self.target.copy()
        try:
            result=self.ik.solve(normal,self.config.height,self.target,
                feasibility=lambda r:self.controller.feasibility(r,self.data))
            self.target=result.angles.copy()
        except ValueError:
            rejected=True
        previous_error=float(np.max(np.abs(old_target-self.controller.last_command)))
        failure=None
        try:
            for _ in range(self.substeps):
                if self.data.time+1e-10>=self.next_kick_time:self._kick()
                self._apply_continuous_force()
                self.controller.command(self.data,self.target,self.config.motor_speed,
                    vmax=self.motor_vmax,accel=self.motor_accel)
                mujoco.mj_step(self.model,self.data);mujoco.mj_forward(self.model,self.data)
                self.controller.monitor(self.data)
                if self.camera is not None and self.data.time+1e-10>=self.next_camera_time:
                    self.camera.capture()
                    self.next_camera_time+=1/self.config.camera_hz
        except CollisionError as error:
            failure='physics:'+str(error)
        self.elapsed+=self.config.control_dt
        local,rot,collision_local=self._ball();xy=local[:2]
        self.velocity=(xy-self.last_xy)/self.config.control_dt
        self.last_xy=xy.copy()
        if np.any(self.hull[:,:2]@collision_local[self.surface_axes]+self.hull[:,2]>-self.margin) or local[2]<-self.radius:
            failure=failure or 'ball_lost'
        reward,self.reward_terms=compute_reward(xy,self.velocity,action,self.previous_action,
            self.config.control_dt,version=self.config.reward_version,
            ik_rejected=rejected,failure=failure)
        self.previous_action=action.copy()
        terminated=failure is not None
        truncated=self.elapsed+1e-9>=self.config.episode_seconds and not terminated
        self.done=terminated or truncated
        info=self._info(xy,failure,rejected)
        info['previous_command_error_deg']=math.degrees(previous_error)
        return self._obs(xy,rot),float(reward),terminated,truncated,info

    def render(self):
        if self.render_mode!='rgb_array':return None
        if self.renderer is None:self.renderer=mujoco.Renderer(self.model,height=480,width=640)
        self.renderer.update_scene(self.data,camera='plate_cam')
        return self.renderer.render()

    def close(self):
        if self.camera is not None:self.camera.close()
        if self.renderer is not None:self.renderer.close();self.renderer=None
