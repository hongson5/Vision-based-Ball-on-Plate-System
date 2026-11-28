"""Shared MuJoCo object lookup and linkage geometry helpers."""

import math

import mujoco
import numpy as np

from .constants import CLOSURE_TOL, HINGE_VECTOR_TOL


def _id(model, kind, name):
    result = mujoco.mj_name2id(model, kind, name)
    if result < 0:
        raise ValueError(f"Missing MuJoCo object '{name}'.")
    return result



def _matrix(quaternion):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, quaternion)
    return result.reshape(3, 3)



def _quaternion(rotation):
    result = np.empty(4)
    mujoco.mju_mat2Quat(result, np.ascontiguousarray(rotation).ravel())
    result /= np.linalg.norm(result)
    if result[0] < 0:
        result *= -1
    return result



def _rotation(axis, angle):
    axis = np.asarray(axis)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)



def _hinge_angle(axis, source, target):
    source_perp = source - axis * (axis @ source)
    target_perp = target - axis * (axis @ target)
    if min(np.linalg.norm(source_perp), np.linalg.norm(target_perp)) < HINGE_VECTOR_TOL:
        raise ValueError("Degenerate passive hinge vector.")
    angle = math.atan2(axis @ np.cross(source_perp, target_perp), source_perp @ target_perp)
    if np.linalg.norm(_rotation(axis, angle) @ source - target) > CLOSURE_TOL:
        raise ValueError("Passive hinge vector does not close within CAD tolerance.")
    return angle



def _angular_error(first, second):
    delta = _quaternion(first.T @ second)
    return 2 * math.atan2(np.linalg.norm(delta[1:]), abs(delta[0]))

