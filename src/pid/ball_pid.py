"""Camera-feedback PID control for keeping a ball near the plate center."""

from dataclasses import dataclass
import math

import numpy as np

from src.inverse_kinematics.acceleration_mapping import GRAVITY


@dataclass(frozen=True)
class BallFeedback:
    position_xy: np.ndarray
    velocity_xy: np.ndarray
    acceleration_xy: np.ndarray


class BallPIDController:
    def __init__(self, kp=14.044231, kd=5.165728, max_tilt_deg=5.0, velocity_filter_s=0.08,
                 ki=0.877757, integral_limit=0.05):
        values = (kp, kd, ki, max_tilt_deg, velocity_filter_s, integral_limit)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("PID settings must be finite.")
        if kp < 0 or kd < 0 or ki < 0 or kp + kd + ki == 0:
            raise ValueError("At least one PID gain must be positive.")
        if not 0 < max_tilt_deg < 90 or velocity_filter_s <= 0 or integral_limit <= 0:
            raise ValueError("Tilt, velocity filter and integral limit settings are invalid.")
        self.kp = float(kp)
        self.kd = float(kd)
        self.ki = float(ki)
        self.max_tilt_rad = math.radians(max_tilt_deg)
        self.velocity_filter_s = float(velocity_filter_s)
        self.integral_limit = float(integral_limit)
        self.reset()

    def reset(self):
        self._last_position = None
        self._last_time = None
        self._velocity = np.zeros(2)
        self._position_integral = np.zeros(2)

    def update(self, position_xy, timestamp, velocity_xy=None):
        """Update the controller and return the current feedback.

        ``velocity_xy`` optionally overrides the internally filtered
        finite-difference velocity. Callers that already measure velocity from
        the same camera features the policy observes pass it, so the expert and
        the policy act on the same signal. The override is still low-pass
        filtered. Omitting it preserves the original behaviour exactly.
        """
        position = np.asarray(position_xy, dtype=float)
        timestamp = float(timestamp)
        if position.shape != (2,) or not np.all(np.isfinite(position)) or not math.isfinite(timestamp):
            raise ValueError("Position and timestamp must be finite.")

        dt = None if self._last_time is None else timestamp - self._last_time
        if velocity_xy is not None:
            supplied = np.asarray(velocity_xy, dtype=float)
            if supplied.shape != (2,) or not np.all(np.isfinite(supplied)):
                raise ValueError("Velocity override must contain two finite values.")
            measured_velocity = supplied
        elif dt is None or dt <= 0 or dt > 0.5:
            measured_velocity = np.zeros(2)
        else:
            measured_velocity = (position - self._last_position) / dt
        if dt is None or dt <= 0 or dt > 0.5:
            self._velocity = np.asarray(measured_velocity, dtype=float).copy()
        else:
            alpha = 1 - math.exp(-dt / self.velocity_filter_s)
            self._velocity += alpha * (measured_velocity - self._velocity)

        maximum = (5 / 7) * GRAVITY * math.sin(self.max_tilt_rad)
        previous_integral = self._position_integral.copy()
        if dt is not None and 0 < dt <= 0.5 and self.ki > 0:
            candidate_integral = previous_integral + position * dt
            integral_magnitude = float(np.linalg.norm(candidate_integral))
            if integral_magnitude > self.integral_limit:
                candidate_integral *= self.integral_limit / integral_magnitude

            proportional_derivative = -self.kp * position - self.kd * self._velocity
            candidate_acceleration = proportional_derivative - self.ki * candidate_integral
            integral_delta = -self.ki * (candidate_integral - previous_integral)
            # If the integral term is pushing an already saturated command
            # farther into saturation, hold it for this sample (anti-windup).
            if (np.linalg.norm(candidate_acceleration) <= maximum
                    or np.dot(candidate_acceleration, integral_delta) <= 0):
                self._position_integral = candidate_integral

        acceleration = (-self.kp * position - self.kd * self._velocity
                        - self.ki * self._position_integral)
        magnitude = float(np.linalg.norm(acceleration))
        if magnitude > maximum:
            acceleration *= maximum / magnitude

        self._last_position = position.copy()
        self._last_time = timestamp
        return BallFeedback(position.copy(), self._velocity.copy(), acceleration)


# Keep the old name for callers that used the PD controller before the
# integral term was added. Passing ki=0 retains the original PD behavior.
BallPDController = BallPIDController
