"""Map desired ball acceleration to a geometrical plate normal."""

import math

import numpy as np

from src.inverse_kinematics.tilt_mapping import direction_to_normal


GRAVITY = 9.81


def normal_for_acceleration(acceleration_xy, max_tilt_rad):
    """Convert desired horizontal ball acceleration into the plate normal."""
    acceleration = np.asarray(acceleration_xy, dtype=float)
    if acceleration.shape != (2,) or not np.all(np.isfinite(acceleration)):
        raise ValueError("acceleration_xy must contain two finite values.")
    if not math.isfinite(max_tilt_rad) or not 0 < max_tilt_rad < math.pi / 2:
        raise ValueError("max_tilt_rad must be between zero and 90 degrees.")

    magnitude = float(np.linalg.norm(acceleration))
    max_acceleration = (5 / 7) * GRAVITY * math.sin(max_tilt_rad)
    if magnitude > max_acceleration:
        acceleration = acceleration * (max_acceleration / magnitude)
        magnitude = max_acceleration
    if magnitude < 1e-12:
        return np.array((0.0, 0.0, 1.0))

    tilt = math.asin(magnitude / ((5 / 7) * GRAVITY))
    return direction_to_normal(acceleration, tilt)
