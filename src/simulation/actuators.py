"""Measured motor state and rate/acceleration-limited position servo commands."""

import math

import numpy as np

from .motion_profile import TrapezoidalProfile


class ActuatorMixin:
    def measured_angles(self, data):
        return data.qpos[self.motor_addresses].copy()


    def command(self, data, angles, speed=0.3, vmax=None, accel=None):
        """Advance the servo toward ``angles`` under a trapezoidal profile.

        ``vmax``/``accel`` are rad/s and rad/s^2. When omitted the configured
        profile is used. A speed-only limiter is retained for legacy callers
        that pass ``speed`` without acceleration limits.
        """
        angles = np.asarray(angles, dtype=float)
        if angles.shape != (3,) or not np.all(np.isfinite(angles)) or not math.isfinite(speed) or speed <= 0:
            raise ValueError("Expected three finite motor angles and a positive speed.")
        if np.any(angles < self.ik.joint_limits[:, 0]) or np.any(angles > self.ik.joint_limits[:, 1]):
            raise ValueError("Motor command exceeds joint limits.")
        dt = float(self.model.opt.timestep)
        if vmax is None or accel is None:
            # Legacy speed-limited behaviour: constant rate toward the target.
            increment = speed * dt
            self.last_command += np.clip(angles - self.last_command, -increment, increment)
        else:
            if self._profile is None:
                self._profile = TrapezoidalProfile(vmax, accel)
            elif self._profile.vmax != vmax or self._profile.accel != accel:
                self._profile = TrapezoidalProfile(vmax, accel)
            self.last_command = self._profile.advance(self.last_command, angles, dt)
        data.ctrl[self.actuator_ids] = self.last_command
        return self.last_command.copy()


    def configure_profile(self, vmax, accel):
        """Set the trapezoidal limits used by later ``command`` calls."""
        if not math.isfinite(vmax) or vmax <= 0 or not math.isfinite(accel) or accel <= 0:
            raise ValueError("Motor vmax and accel must be positive and finite.")
        self._profile = TrapezoidalProfile(vmax, accel)
        return self._profile


    def stop(self, data):
        self.last_command = self.measured_angles(data)
        data.ctrl[self.actuator_ids] = self.last_command
        if getattr(self, '_profile', None) is not None:
            self._profile.reset(self.last_command)
