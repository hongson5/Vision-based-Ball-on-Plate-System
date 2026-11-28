"""Initialize the simulated ball in the current plate frame."""

import math

import mujoco
import numpy as np


BALL_CLEARANCE = 5e-4


def initialize_ball_state(model, data, plate_frame, offset_xy=(0.0, 0.0),
                          velocity_xy=(0.0, 0.0), clearance=BALL_CLEARANCE):
    """Place the free ball near the plate and give it a plate-frame velocity.

    ``offset_xy`` and ``velocity_xy`` are expressed in the current
    ``plate_frame`` axes. The ball is placed one radius plus ``clearance``
    above the top-surface frame, so a positive clearance avoids an initial
    mesh penetration while still making the disturbance start at the plate.
    The freejoint quaternion and angular velocity are intentionally preserved.
    """
    offset = np.asarray(offset_xy, dtype=float)
    velocity = np.asarray(velocity_xy, dtype=float)
    if offset.shape != (2,) or velocity.shape != (2,):
        raise ValueError("Ball offset and velocity must contain two values.")
    if not np.all(np.isfinite(offset)) or not np.all(np.isfinite(velocity)):
        raise ValueError("Ball offset and velocity must be finite.")
    if not math.isfinite(clearance) or clearance < 0:
        raise ValueError("Ball clearance must be finite and nonnegative.")

    freejoint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_freejoint")
    if freejoint < 0 or model.jnt_type[freejoint] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected a free joint named 'ball_freejoint'.")
    ball_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    if ball_geom < 0 or model.geom_type[ball_geom] != mujoco.mjtGeom.mjGEOM_SPHERE:
        raise ValueError("Expected spherical geom 'ball_geom'.")
    radius = float(model.geom_size[ball_geom, 0])
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Ball radius must be positive and finite.")

    origin, rotation = plate_frame.update(model, data)
    position = (origin + rotation[:, 0] * offset[0] + rotation[:, 1] * offset[1]
                + rotation[:, 2] * (radius + clearance))
    world_velocity = rotation[:, 0] * velocity[0] + rotation[:, 1] * velocity[1]
    qpos_address = int(model.jnt_qposadr[freejoint])
    qvel_address = int(model.jnt_dofadr[freejoint])
    # A freejoint stores position/quaternion and linear/angular velocity.
    data.qpos[qpos_address:qpos_address + 3] = position
    data.qvel[qvel_address:qvel_address + 3] = world_velocity
    mujoco.mj_forward(model, data)
    return position.copy(), world_velocity.copy()
