"""Watch a trained PPO policy in an interactive MuJoCo viewer. Simulation only."""
import argparse
from dataclasses import asdict, replace
from queue import SimpleQueue
import json
import math
from pathlib import Path
import time
import numpy as np
from .env import BallPlateEnv
from .config import find_config, load_env_config, positive_int


def camera_preview(sensor):
    """Display-only BGR copy; never draw into policy observations/history."""
    import cv2
    if sensor.frame is None:return None
    image=cv2.cvtColor(sensor.frame,cv2.COLOR_RGB2BGR)
    target=tuple(int(round(v))for v in sensor.target_px)
    cv2.drawMarker(image,target,(255,0,0),cv2.MARKER_CROSS,14,1)
    if sensor.valid:
        xy=sensor.target_px+sensor.measured_xy*np.array((sensor.width/2,sensor.height/2))
        cv2.circle(image,tuple(int(round(v))for v in xy),6,(0,255,0),1)
    cv2.putText(image,f'valid={int(sensor.valid)} age={sensor.age*1000:.0f}ms',
                (5,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,255),1)
    return image


def apply_manual_push(env, direction, delta_v):
    """Add plate-tangent velocity without teleporting or modifying policy input."""
    import mujoco
    direction=np.asarray(direction,dtype=float)
    if direction.shape!=(2,)or not np.isfinite(direction).all()or np.linalg.norm(direction)==0:
        raise ValueError('Expected nonzero finite XY direction')
    if not math.isfinite(delta_v)or not 0<delta_v<=1:raise ValueError('Push delta-v must be0..1m/s')
    delta=direction/np.linalg.norm(direction)*delta_v
    _,rotation=env.frame.update(env.model,env.data)
    env.data.qvel[env._ball_dof:env._ball_dof+3]+=rotation[:,:2]@delta
    mujoco.mj_forward(env.model,env.data)
    return delta


def apply_playback_overrides(config, args):
    """Keep scheduled kicks and sustained excitation independently switchable."""
    if args.no_auto_kicks:config=replace(config,kick_delta_v=0.)
    if args.no_continuous_force:config=replace(config,continuous_accel=0.)
    if args.episode_seconds is not None:config=replace(config,episode_seconds=args.episode_seconds)
    return config


def make_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--episodes',type=positive_int,default=10)
    parser.add_argument('--seed',type=int,default=1000007)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--speed',type=float,default=1.,help='Playback speed:1=real time,0.5=half speed')
    parser.add_argument('--show-camera',action='store_true',help='Show simulated policy camera alongside 3D viewer (vision/pixels only)')
    parser.add_argument('--interactive',action='store_true',help='I/K=+/-plate Y, J/L=-/+plate X manual pushes in viewer')
    parser.add_argument('--push-delta-v',type=float,default=.05,help='Manual push velocity increment in m/s')
    parser.add_argument('--no-auto-kicks',action='store_true',help='Disable scheduled random kicks only for this playback')
    parser.add_argument('--no-continuous-force',action='store_true',help='Disable sustained oscillatory excitation only for this playback')
    parser.add_argument('--episode-seconds',type=float,help='Override playback episode duration')
    return parser


def main(argv=None):
    parser=make_parser()
    args=parser.parse_args(argv)
    if not math.isfinite(args.push_delta_v)or not 0<args.push_delta_v<=1:parser.error('--push-delta-v must be in(0,1]m/s')
    if not math.isfinite(args.speed)or args.speed<=0:parser.error('--speed must be positive and finite')
    if args.seed<0 or args.seed+args.episodes>=2**32:parser.error('Invalid episode seed range')
    from stable_baselines3 import PPO
    import mujoco.viewer
    try:
        config=apply_playback_overrides(load_env_config(find_config(args.model)),args)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    pending_pushes=SimpleQueue()
    directions={ord('I'):(0,1),ord('K'):(0,-1),ord('J'):(-1,0),ord('L'):(1,0)}
    def on_key(key):
        if args.interactive and key in directions:pending_pushes.put(directions[key])
    if args.show_camera:
        import cv2
        window='RL simulated plate_cam - Q/Esc quits'
    policy=PPO.load(str(args.model),device=args.device)
    env=BallPlateEnv(config)
    try:
        env.set_difficulty(1.0)
        print('Full-difficulty checkpoint scenario: '+json.dumps(asdict(config),sort_keys=True),flush=True)
        obs,info=env.reset(seed=args.seed)
        with mujoco.viewer.launch_passive(env.model,env.data,key_callback=on_key)as viewer:
            viewer.cam.distance=.65
            viewer.cam.azimuth=90
            viewer.cam.elevation=-35
            viewer.cam.lookat[:]=np.array([0.,0.,config.height])
            print('RL playback only; no PID or motor serial. Close viewer to stop.',flush=True)
            if args.interactive:print('Focus MuJoCo window: I/K push +/-plate Y; J/L push -/+plate X. Increment='+str(args.push_delta_v)+'m/s',flush=True)
            for episode in range(args.episodes):
                if not viewer.is_running():break
                if episode:
                    with viewer.lock():obs,info=env.reset(seed=args.seed+episode)
                # Never carry key presses from an ended episode into the next.
                while not pending_pushes.empty():pending_pushes.get()
                total=0.;finished=False;manual_count=0
                deadline=time.monotonic()
                for step in range(math.ceil(config.episode_seconds/config.control_dt)+1):
                    if not viewer.is_running():return 0
                    action,_=policy.predict(obs,deterministic=True)
                    with viewer.lock():
                        while not pending_pushes.empty():
                            delta=apply_manual_push(env,pending_pushes.get(),args.push_delta_v)
                            manual_count+=1
                            print(f'MANUAL PUSH {manual_count}: plate delta_v={delta.tolist()}m/s',flush=True)
                        obs,reward,terminated,truncated,info=env.step(action)
                    total+=reward
                    viewer.sync()
                    if args.show_camera:
                        frame=camera_preview(env.camera)
                        if frame is not None:
                            cv2.imshow(window,frame)
                            key=cv2.waitKey(1)&0xff
                            if key in (27,ord('q'))or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:return 0
                    deadline+=config.control_dt/args.speed
                    remaining=deadline-time.monotonic()
                    if remaining>0:time.sleep(remaining)
                    if terminated or truncated:
                        finished=True
                        print(f"Episode {episode+1}/{args.episodes}: return={total:.3f}, duration={(step+1)*config.control_dt:.2f}s, failure={info['failure']}, difficulty={info['difficulty']:.2f}, auto_kicks={info['kick_count']}, manual_pushes={manual_count}",flush=True)
                        break
                if not finished:raise RuntimeError('Episode exceeded configured horizon')
    finally:
        try:env.close()
        finally:
            if args.show_camera:cv2.destroyAllWindows()
    return 0

if __name__=='__main__':raise SystemExit(main())
