"""Apply external force pulses to the simulated ball."""

import math

import mujoco
import numpy as np


class BallDisturbance:
    """Apply short external force pulses to the ball in plate-frame axes."""

    def __init__(self, model, force=0.03, duration=0.06):
        if not math.isfinite(force) or force <= 0:
            raise ValueError("Disturbance force must be positive and finite.")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Disturbance duration must be positive and finite.")
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
        if body_id < 0:
            raise ValueError("Expected a body named 'ball'.")
        self.body_id = int(body_id)
        self.force = float(force)
        self.duration = float(duration)
        self._force_xy = np.zeros(2)
        self._end_time = None

    @property
    def active(self):
        return self._end_time is not None

    @property
    def direction(self):
        return self._force_xy.copy()

    def kick(self, direction_xy, timestamp):
        """Start or replace a force pulse in the plate frame."""
        direction = np.asarray(direction_xy, dtype=float)
        timestamp = float(timestamp)
        if direction.shape != (2,) or not np.all(np.isfinite(direction)):
            raise ValueError("Disturbance direction must contain two finite values.")
        if np.linalg.norm(direction) < 1e-12:
            self.clear()
            return
        if not math.isfinite(timestamp):
            raise ValueError("Disturbance timestamp must be finite.")
        self._force_xy = self.force * direction / np.linalg.norm(direction)
        self._end_time = timestamp + self.duration

    def apply(self, data, plate_rotation):
        """Set the current world-frame force before ``mujoco.mj_step``."""
        data.xfrc_applied[self.body_id, :] = 0.0
        if self._end_time is None:
            return False
        if data.time >= self._end_time:
            self._end_time = None
            self._force_xy[:] = 0.0
            return False
        rotation = np.asarray(plate_rotation, dtype=float)
        if rotation.shape != (3, 3) or not np.all(np.isfinite(rotation)):
            raise ValueError("Plate rotation must be a finite 3x3 matrix.")
        world_force = rotation[:, 0] * self._force_xy[0] + rotation[:, 1] * self._force_xy[1]
        data.xfrc_applied[self.body_id, :3] = world_force
        return True

    def clear_force(self, data):
        """Clear MuJoCo's one-step force buffer without ending the pulse."""
        data.xfrc_applied[self.body_id, :] = 0.0

    def clear(self, data=None):
        """Stop the pulse and clear any force left in MuJoCo's input buffer."""
        self._end_time = None
        self._force_xy[:] = 0.0
        if data is not None:
            self.clear_force(data)
