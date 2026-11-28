"""Trapezoidal position profile for a rate/acceleration-limited axis.

The firmware limits both speed and acceleration, so a commanded reversal costs
real time: the axis must decelerate to zero before it can move the other way.
A plain rate limiter cannot represent that, and a policy trained against it
learns to expect instantaneous reversals.
"""
import math

import numpy as np


class TrapezoidalProfile:
    """Per-axis trapezoidal velocity planner.

    ``advance(target, dt)`` moves each axis toward ``target`` under a speed
    limit ``vmax`` and an acceleration limit ``accel``. The axis decelerates
    early enough to stop exactly on the target instead of overshooting.
    """

    def __init__(self, vmax, accel):
        if not math.isfinite(vmax) or vmax <= 0:
            raise ValueError('vmax must be positive and finite')
        if not math.isfinite(accel) or accel <= 0:
            raise ValueError('accel must be positive and finite')
        self.vmax = float(vmax)
        self.accel = float(accel)
        self.velocity = np.zeros(3)

    def reset(self, position):
        self.velocity = np.zeros(3)

    def advance(self, position, target, dt):
        """Return the new axis positions after one timestep."""
        position = np.asarray(position, dtype=float)
        target = np.asarray(target, dtype=float)
        if position.shape != (3,) or target.shape != (3,):
            raise ValueError('Expected three-axis position and target')
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(target)):
            raise ValueError('Position and target must be finite')
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('dt must be positive and finite')
        next_position = position.copy()
        for index in range(3):
            error = float(target[index] - position[index])
            if abs(error) < 1e-12:
                self.velocity[index] = 0.
                continue
            # Speed that can still be shed to rest exactly on the target.
            braking_speed = math.sqrt(2. * self.accel * abs(error))
            desired_speed = math.copysign(min(self.vmax, braking_speed), error)
            # Accelerate or brake toward the desired speed within one timestep.
            max_change = self.accel * dt
            change = desired_speed - float(self.velocity[index])
            self.velocity[index] += max(-max_change, min(max_change, change))
            step = float(self.velocity[index]) * dt
            # Never step past the target; clamp and stop instead.
            if abs(step) > abs(error):
                next_position[index] = float(target[index])
                self.velocity[index] = 0.
            else:
                next_position[index] = position[index] + step
        return next_position
