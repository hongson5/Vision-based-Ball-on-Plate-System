"""Hardware-free adapter for a versioned vision PPO checkpoint.

Only calibrated homography-relative world XY measurements, accepted servo command
estimates, and previous model actions enter the actor. This module deliberately
never imports the simulation environment, training entry point, or camera module.
The caller owns frame acquisition, loss/WAITING decisions, IK, and hardware.
"""
from collections import deque
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from src.inverse_kinematics.tilt_mapping import direction_to_normal


class RealVisionPolicy:
    """Run deterministic inference on the model clock with held camera features.

    ``position_error_m`` is ball minus fixed target in homography world XY metres,
    NOT a PID correction vector. ``commands_rad`` must be the last accepted real
    commands (execute) or previous shadow IK command estimate, in servo order.
    Legacy normalized-image input units are derived from nominal simulation
    geometry. No rl_vision field or separate RL calibration is required.
    """

    def __init__(self, model_path, calibration, max_tilt_deg, tilt_sign,
                 device='cpu', policy=None):
        self.max_tilt_deg = self._positive(max_tilt_deg, 'max_tilt_deg')
        if self.max_tilt_deg >= 90:
            raise ValueError('max_tilt_deg must be less than 90')
        if isinstance(tilt_sign, bool) or tilt_sign not in (-1, 1):
            raise ValueError('tilt_sign must be -1 or +1')
        self.tilt_sign = int(tilt_sign)
        self.model_path = Path(model_path)
        config_path = next((directory / 'config.json' for directory in
                            (self.model_path.parent, self.model_path.parent.parent)
                            if (directory / 'config.json').is_file()), None)
        if config_path is None:
            raise FileNotFoundError('No config.json alongside checkpoint or its parent directory')
        payload = json.loads(config_path.read_text(encoding='utf-8'))
        if payload.get('schema_version') != 1 or isinstance(payload.get('schema_version'), bool):
            raise ValueError('Unsupported checkpoint metadata schema; expected schema_version 1')
        config = payload.get('env_config')
        if not isinstance(config, dict) or config.get('mode') != 'vision':
            raise ValueError('RealVisionPolicy requires an explicit vision checkpoint (not state/pixels)')
        self.config = dict(config)
        self.frame_stack = self._integer(config.get('frame_stack'), 'frame_stack')
        width = self._integer(config.get('camera_width'), 'camera_width')
        height = self._integer(config.get('camera_height'), 'camera_height')
        self.camera_hz = self._positive(config.get('camera_hz'), 'camera_hz')
        self.control_dt = self._positive(config.get('control_dt'), 'control_dt')
        self.model_max_tilt_deg = self._positive(config.get('max_tilt_deg'), 'model max_tilt_deg')
        if self.model_max_tilt_deg >= 90:
            raise ValueError('model max_tilt_deg must be less than 90')
        self.observation_size = self.frame_stack * 6 + 5
        self.observation_schema = (f'v2:vision:stack{self.frame_stack}:camera{width}x{height}'
                                   ':fixed_target_pixels:no_privileged_state')
        observation_version = config.get('observation_version', 2)
        if type(observation_version) is not int or observation_version not in (2, 3):
            raise ValueError('observation_version must be integer 2 or 3')
        self.observation_version = observation_version
        if observation_version==3:
            # Version 3 drops the actuator-state block: the board's accepted
            # target is not its achieved position, so that input is not
            # comparable between simulation and hardware.
            self.observation_size = self.frame_stack * 6 + 2
            self.observation_schema = (f'v3:vision:stack{self.frame_stack}:camera{width}x{height}'
                                       ':fixed_target_pixels:no_actuator_state')
        if payload.get('observation_schema', {}).get('fields') != self.observation_schema:
            raise ValueError('Checkpoint observation schema mismatch')
        action_metadata = payload.get('action_schema', {})
        if 'shape' in action_metadata and action_metadata['shape'] != [2]:
            raise ValueError('Checkpoint action schema must have shape [2]')
        if ('max_tilt_deg' in action_metadata and
                action_metadata['max_tilt_deg'] != self.model_max_tilt_deg):
            raise ValueError('Checkpoint action max_tilt_deg disagrees with env_config')
        digest = hashlib.sha256()
        with self.model_path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        from .observation_geometry import nominal_world_to_image
        self.world_to_normalized_image = nominal_world_to_image(config)
        if policy is None:
            from stable_baselines3 import PPO
            policy = PPO.load(str(self.model_path), device=device)
        self.policy = policy
        for attribute, shape in (('observation_space', (self.observation_size,)),
                                 ('action_space', (2,))):
            space = getattr(policy, attribute, None)
            if space is not None:
                # Structural Box checks also permit dependency-free injected actors.
                if (getattr(space, 'shape', None) != shape or
                        not hasattr(space, 'low') or not hasattr(space, 'high') or
                        np.asarray(space.low).shape != shape or np.asarray(space.high).shape != shape):
                    raise ValueError(f'Policy {attribute} must be a Box with shape {shape}')
                if attribute == 'action_space' and (not np.all(np.asarray(space.low) == -1)
                                                    or not np.all(np.asarray(space.high) == 1)):
                    raise ValueError('Policy action Box must have bounds [-1, 1]')
        self.metadata = {
            'model_path': str(self.model_path), 'model_sha256': digest.hexdigest(),
            'config_path': str(config_path), 'schema_version': 1,
            'observation_schema': self.observation_schema, 'env_config': dict(config),
            'input_units': 'legacy normalized image; nominal geometry derived automatically',
            'model_max_tilt_deg': self.model_max_tilt_deg,
            'physical_max_tilt_deg': self.max_tilt_deg, 'tilt_sign': self.tilt_sign,
            'device': str(device), 'policy_hz_limit': min(50., 1 / self.control_dt),
        }
        self.reset()

    @staticmethod
    def _array(value, shape, name):
        try:
            result = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name} must be finite with shape {shape}') from exc
        if result.shape != shape or not np.isfinite(result).all():
            raise ValueError(f'{name} must be finite with shape {shape}')
        return result.copy()

    @staticmethod
    def _positive(value, name):
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name} must be positive and finite') from exc
        if isinstance(value, bool) or not math.isfinite(result) or result <= 0:
            raise ValueError(f'{name} must be positive and finite')
        return result

    @classmethod
    def _integer(cls, value, name):
        number = cls._positive(value, name)
        if number != int(number):
            raise ValueError(f'{name} must be a positive integer')
        return int(number)

    @staticmethod
    def _advance_deadline(deadline, now, period):
        if deadline is None:
            return now + period
        skipped = max(1, math.floor((now - deadline + 1e-10) / period) + 1)
        return deadline + skipped * period

    def reset_history(self):
        """Enter WAITING: clear stack and previous action, without inferring.

        This explicit real-loop loss boundary differs from uninterrupted training
        (which holds image XY and ages missing detections). The caller must invoke
        this on detection loss and must not infer on invalid frames.
        """
        self._rows = deque((np.zeros(6, dtype=np.float32) for _ in range(self.frame_stack)),
                           maxlen=self.frame_stack)
        self.measured_xy = np.zeros(2, dtype=np.float32)
        self.previous_action = np.zeros(2, dtype=np.float32)
        self._last_detection_time = None
        self._last_timestamp = None
        self._next_capture = None
        self._next_policy = None
        self.last_diagnostics = {'state': 'WAITING'}

    def reset(self):
        """Reset the inference episode; no hardware operations or inference."""
        self.reset_history()

    def step(self, position_error_m, timestamp, commands_rad):
        """Consume one fresh valid frame; return a unit normal or ``None``.

        Capture uses actual frame timestamps, no interpolated/duplicate samples.
        Camera and actor have independent deadlines: actor ticks may reuse held
        features, with the latest row's age updated exactly as camera.vision().
        Missed deadlines are skipped, never replayed in a burst.
        Missing detection (None) enters WAITING; malformed finite inputs raise.
        """
        if position_error_m is None:
            self.reset_history()
            return None
        position = self._array(position_error_m, (2,), 'position_error_m')
        commands = self._array(commands_rad, (3,), 'commands_rad')
        if self.observation_version==3:
            # Actuator state is not part of the v3 observation; still validate
            # the caller's input so a malformed value is still rejected.
            del commands
        try:
            now = float(timestamp)
        except (ValueError, TypeError) as exc:
            raise ValueError('timestamp must be finite and monotonic') from exc
        if not math.isfinite(now) or (self._last_timestamp is not None and now < self._last_timestamp):
            raise ValueError('timestamp must be finite and monotonic; reset after clock changes')
        self._last_timestamp = now
        if self._next_capture is None or now + 1e-10 >= self._next_capture:
            xy = (self.world_to_normalized_image @ position).astype(np.float32)
            velocity = np.zeros(2, dtype=np.float32)
            if self._last_detection_time is not None and now > self._last_detection_time:
                velocity = (xy - self.measured_xy) / (now - self._last_detection_time)
            row = np.concatenate((xy, velocity, (1., 0.))).astype(np.float32)
            if not np.isfinite(row).all():
                raise ValueError('Calibrated camera features must be finite float32')
            self._rows.append(row)
            self.measured_xy = xy.copy()
            self._last_detection_time = now
            self._next_capture = self._advance_deadline(self._next_capture, now, 1 / self.camera_hz)
        if self._next_policy is not None and now + 1e-10 < self._next_policy:
            return None
        rows = np.stack(self._rows)
        age = max(0., now - self._last_detection_time)
        rows[-1, -1] = age
        if self.observation_version==3:
            obs = np.concatenate((rows.reshape(-1), self.previous_action)).astype(np.float32)
        else:
            obs = np.concatenate((rows.reshape(-1), commands / np.pi, self.previous_action)).astype(np.float32)
        if not np.isfinite(obs).all():
            raise ValueError('Policy observation must be finite float32')
        prediction = self.policy.predict(obs, deterministic=True)
        raw_action = self._array(prediction[0] if isinstance(prediction, tuple) else prediction,
                                 (2,), 'policy action')
        # Match training's component clipping followed by unit-disk projection.
        action = np.clip(raw_action, -1., 1.)
        action /= max(1., float(np.linalg.norm(action)))
        model_tilt = self.model_max_tilt_deg * float(np.linalg.norm(action))
        applied_tilt = min(model_tilt, self.max_tilt_deg)
        normal = direction_to_normal(action * self.tilt_sign, math.radians(applied_tilt))
        self.previous_action = action.astype(np.float32)
        self._next_policy = self._advance_deadline(self._next_policy, now, max(self.control_dt, .02))
        self.last_diagnostics = {
            'state': 'ACTIVE', 'timestamp': now, 'observation': obs.tolist(),
            'action': action.tolist(), 'raw_action': raw_action.tolist(),
            'normal': normal.tolist(), 'model_tilt_deg': model_tilt,
            'applied_tilt_deg': applied_tilt,
            'action_saturated': bool(np.any(raw_action != action)),
            'tilt_saturated': bool(model_tilt > self.max_tilt_deg),
            'saturated': bool(np.any(raw_action != action) or model_tilt > self.max_tilt_deg),
            'age_seconds': age,
        }
        return normal
