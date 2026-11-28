"""PID expert that produces actor actions from camera-only observations.

The expert uses exactly the camera-derived features the actor sees, so the
imitation targets teach the policy a mapping it can actually reproduce. It
never reads privileged ball state.
"""
import math

import numpy as np

from src.pid.ball_pid import BallPIDController
from src.inverse_kinematics.acceleration_mapping import normal_for_acceleration


class PIDExpert:
    """Map camera features (same units as the actor sees) to a unit-disk action.

    ``features`` is the latest camera row ``[x, y, vx, vy, valid, age]`` in
    half-image-normalized units. The expert converts them to plate metres with
    the configured camera Jacobian, runs a PD+I law, and maps the resulting
    desired acceleration to a tilt action.
    """

    def __init__(self, config, camera_pixel_to_world, kp=8.0, kd=2.8, ki=0.0,
                 velocity_filter_s=0.08):
        self.config = config
        self.pixel_to_world = np.asarray(camera_pixel_to_world, dtype=float)
        if self.pixel_to_world.shape != (2, 2):
            raise ValueError('camera_pixel_to_world must be a 2x2 matrix')
        self.pid = BallPIDController(kp=kp, kd=kd, ki=ki,
                                     max_tilt_deg=config.max_tilt_deg,
                                     velocity_filter_s=velocity_filter_s)

    def reset(self):
        self.pid.reset()

    def action(self, features, timestamp):
        """Return the unit-disk action for one camera row, or zeros."""
        features = np.asarray(features, dtype=float)
        if features.shape != (6,) or not np.all(np.isfinite(features)):
            raise ValueError('camera features must be six finite values')
        if features[4] < 0.5:
            return np.zeros(2, dtype=np.float32)
        xy = self.pixel_to_world @ features[:2]
        velocity = self.pixel_to_world @ features[2:4]
        # The camera-reported velocity is passed in explicitly so the expert
        # reacts to exactly the velocity signal the policy observes.
        feedback = self.pid.update(xy, timestamp, velocity_xy=velocity)
        world_acceleration = np.array((*feedback.acceleration_xy, 0.))
        max_tilt = math.radians(self.config.max_tilt_deg)
        normal = normal_for_acceleration(world_acceleration[:2], max_tilt)
        length = float(np.linalg.norm(normal[:2]))
        if length < 1e-12:
            return np.zeros(2, dtype=np.float32)
        magnitude = math.atan2(length, float(normal[2])) / max_tilt
        return np.asarray(normal[:2] / length * min(magnitude, 1.0), dtype=np.float32)
