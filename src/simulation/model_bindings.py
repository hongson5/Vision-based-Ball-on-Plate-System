"""Model topology validation, named bindings and shared controller data."""

import mujoco
import numpy as np

from src.inverse_kinematics.inv_kinematics import BALL_NAMES, MOTOR_NAMES, PASSIVE_NAMES

from .constants import MODEL_GEOMETRY_TOL, MODEL_REFERENCE_TOL
from .math3d import _id


class ModelBindings:
    def __init__(self, model, ik):
        self.model, self.ik = model, ik
        joint_kind, body_kind = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
        self.motor_ids = np.array([_id(model, joint_kind, name) for name in MOTOR_NAMES])
        self.actuator_ids = np.array([
            _id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in MOTOR_NAMES
        ])
        self.motor_addresses = model.jnt_qposadr[self.motor_ids].copy()
        self.passive_ids = [_id(model, joint_kind, name) for name in PASSIVE_NAMES]
        self.ball_ids = [_id(model, joint_kind, name) for name in BALL_NAMES]
        self.site_id = _id(model, mujoco.mjtObj.mjOBJ_SITE, "plate_frame")
        self.plate_id = _id(model, body_kind, "solid1")
        self.root_id = _id(model, body_kind, "part_1")
        self.floor_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.ball_geom_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        self.surface_id = _id(model, mujoco.mjtObj.mjOBJ_GEOM, "plate_surface_collision")
        self.weld_ids = [_id(model, mujoco.mjtObj.mjOBJ_EQUALITY, name)
                         for name in ("coupler1_to_link3", "coupler2_to_link2")]
        self.upper_ids = [_id(model, body_kind, name) for name in ("part_7_2", "part_7_3", "part_7")]
        self.lower_ids = [_id(model, body_kind, name) for name in ("coupler_4", "coupler_5")]
        self.robot_bodies = set()
        for body in range(1, model.nbody):
            parent = body
            while parent != 0 and parent != self.root_id:
                parent = int(model.body_parentid[parent])
            if parent == self.root_id:
                self.robot_bodies.add(body)
        self.scratch = mujoco.MjData(model)
        self.reference = mujoco.MjData(model)
        mujoco.mj_forward(model, self.reference)
        self._validate_model()
        self.last_command = self.reference.qpos[self.motor_addresses].copy()
        self._profile = None


    def _validate_model(self):
        m, ref = self.model, self.reference
        if m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
            raise ValueError("MuJoCo contact checking is disabled.")
        for geom in (self.surface_id, self.ball_geom_id, self.floor_id):
            if not m.geom_contype[geom] or not m.geom_conaffinity[geom]:
                raise ValueError("Plate, ball and floor must have physical collision masks.")
        for index, weld in enumerate(self.weld_ids):
            if (m.eq_type[weld] != mujoco.mjtEq.mjEQ_WELD
                    or m.eq_obj1id[weld] != m.jnt_bodyid[self.motor_ids[index]]
                    or m.eq_obj2id[weld] != self.lower_ids[index]):
                raise ValueError("Loop weld topology differs from the supported model.")
        for joint in list(self.motor_ids) + self.passive_ids + self.ball_ids:
            if not np.allclose(m.jnt_pos[joint], 0, atol=MODEL_REFERENCE_TOL):
                raise ValueError("This reconstruction requires zero joint anchors.")
        if not np.allclose(m.qpos0[self.motor_addresses], self.ik.motor_reference_angles,
                           atol=MODEL_REFERENCE_TOL, rtol=0):
            raise ValueError("Compiled motor references differ from XML IK references.")
        for joint in self.passive_ids:
            if abs(m.qpos0[m.jnt_qposadr[joint]]) > MODEL_REFERENCE_TOL:
                raise ValueError("This reconstruction requires zero passive hinge references.")
        for joint in self.ball_ids:
            address = m.jnt_qposadr[joint]
            if not np.allclose(m.qpos0[address:address + 4], (1, 0, 0, 0)):
                raise ValueError("This reconstruction requires identity ball references.")
        for index, (joint, actuator) in enumerate(zip(self.motor_ids, self.actuator_ids)):
            if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError("Motor joints must be hinges.")
            if m.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT or m.actuator_trnid[actuator, 0] != joint:
                raise ValueError("Actuator must transmit to its named motor joint.")
            if not np.allclose(m.actuator_gear[actuator], (1, 0, 0, 0, 0, 0)):
                raise ValueError("Motor actuator gear must be identity.")
            if (m.actuator_gaintype[actuator] != mujoco.mjtGain.mjGAIN_FIXED
                    or m.actuator_biastype[actuator] != mujoco.mjtBias.mjBIAS_AFFINE
                    or not np.isclose(m.actuator_biasprm[actuator, 1], -m.actuator_gainprm[actuator, 0])):
                raise ValueError("Expected named position servos.")
            if not m.jnt_limited[joint] or not np.allclose(m.jnt_range[joint], self.ik.joint_limits[index]):
                raise ValueError("Compiled motor limits differ from IK geometry.")
            # inheritrange midpoint arithmetic may shift an endpoint by one ulp.
            if m.actuator_ctrllimited[actuator] and (
                m.actuator_ctrlrange[actuator, 0] > self.ik.joint_limits[index, 0] + MODEL_REFERENCE_TOL
                or m.actuator_ctrlrange[actuator, 1] < self.ik.joint_limits[index, 1] - MODEL_REFERENCE_TOL
            ):
                raise ValueError("Actuator control limits exclude IK joint range.")
            if not np.allclose(ref.xanchor[joint], self.ik.base_points[index], atol=MODEL_GEOMETRY_TOL):
                raise ValueError("Compiled motor pivot differs from XML IK.")
            if not np.allclose(ref.xaxis[joint], self.ik.axes[index], atol=MODEL_GEOMETRY_TOL):
                raise ValueError("Compiled motor axis differs from XML IK.")
        if not np.allclose(ref.site_xpos[self.site_id], self.ik.neutral_position, atol=MODEL_GEOMETRY_TOL):
            raise ValueError("Compiled plate origin differs from IK reference.")
        if not np.allclose(ref.site_xmat[self.site_id].reshape(3, 3), self.ik.neutral_rotation, atol=MODEL_GEOMETRY_TOL):
            raise ValueError("Compiled plate orientation differs from IK reference.")
        for joint in self.ball_ids:
            if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_BALL:
                raise ValueError("Expected spherical plate joints.")
        for joint in self.passive_ids:
            if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError("Expected passive hinge joints.")

