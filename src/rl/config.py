"""Explicit SI-unit settings for simulation-only ball balancing."""
import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import math

@dataclass(frozen=True)
class EnvConfig:
    control_dt: float = .02
    episode_seconds: float = 10.
    height: float = .070
    max_tilt_deg: float = 5.
    motor_speed: float = 1.
    initial_radius: float = .01
    max_initial_speed: float = 0.
    kick_delta_v: float = 0.  # upper bound of in-plane velocity impulse, m/s
    kick_interval_min: float = 1.
    kick_interval_max: float = 2.5
    continuous_accel: float = 0.  # bound on applied tangential force / ball mass, m/s²
    continuous_frequency_min: float = .5
    continuous_frequency_max: float = 1.2

    mode: str = 'vision'
    camera_hz: float = 30.
    camera_width: int = 320
    camera_height: int = 240
    frame_stack: int = 4
    reward_version: int = 1  # legacy reward unless explicitly opted in
    disturbance_mix: float = 0.  # probability of equal quiet/kicks/continuous/combined sampling

    # Observation layout. Version 2 (legacy) appends three actuator-command
    # values to the camera rows; version 3 is camera rows plus previous action
    # only, so the actor never sees a quantity whose meaning differs between
    # the simulator and the board.
    observation_version: int = 2

    # Trapezoidal motor profile used by the simulator. Defaults match the
    # firmware LIMITS vmax=600 accel=4000 at 3200 pulses/rev: 600 pulses/s ->
    # 1.178 rad/s and 4000 pulses/s^2 -> 7.854 rad/s^2.
    motor_vmax_rad_s: float = 1.178
    motor_accel_rad_s2: float = 7.854
    # Per-episode uniform jitter fraction applied to both limits.
    motor_vmax_jitter: float = .30
    motor_accel_jitter: float = .40

    def __post_init__(self):
        if type(self.reward_version) is not int or self.reward_version not in (1, 2, 3):
            raise ValueError('reward_version must be integer 1, 2 or 3')
        if type(self.observation_version) is not int or self.observation_version not in (2, 3):
            raise ValueError('observation_version must be integer 2 or 3')
        if not isinstance(self.disturbance_mix, (int, float)) or not math.isfinite(self.disturbance_mix) or not 0 <= self.disturbance_mix <= 1:
            raise ValueError('disturbance_mix must be finite in 0..1')
        if self.mode == 'state':
            raise ValueError("Unsupported observation mode 'state': privileged-state policies are no longer supported; use vision or pixels")
        if self.mode not in ('vision','pixels'):
            raise ValueError(f'Unsupported observation mode {self.mode!r}; use vision or pixels')
        if not all(math.isfinite(v) for k,v in vars(self).items() if k!='mode'):
            raise ValueError('Settings must be finite')
        if (self.camera_hz<=0 or self.camera_hz>1/.001 or self.frame_stack<1
                or int(self.frame_stack)!=self.frame_stack or self.camera_width<84 or self.camera_height<84):
            raise ValueError('Invalid camera settings')
        if not (self.control_dt>0 and self.episode_seconds>0 and self.height>0
                and 0<self.max_tilt_deg<=5 and self.motor_speed>0
                and self.initial_radius>=0 and self.max_initial_speed>=0):
            raise ValueError('Invalid simulation bounds')
        if self.kick_delta_v<0 or not 0<self.kick_interval_min<=self.kick_interval_max:
            raise ValueError('Invalid kick magnitude or interval')
        if self.continuous_accel<0 or not 0<self.continuous_frequency_min<=self.continuous_frequency_max:
            raise ValueError('Invalid continuous force magnitude or frequency')
        if self.motor_vmax_rad_s<=0 or self.motor_accel_rad_s2<=0:
            raise ValueError('Motor vmax and accel must be positive')
        if not 0<=self.motor_vmax_jitter<1 or not 0<=self.motor_accel_jitter<1:
            raise ValueError('Motor jitter must be in 0..1 (exclusive upper bound)')


SCHEMA_VERSION = 1
EVAL_SEED_OFFSET = 1_000_000
SCENARIO_FIELDS = (
    "initial_radius", "max_initial_speed", "kick_delta_v",
    "kick_interval_min", "kick_interval_max", "episode_seconds",
    "continuous_accel", "continuous_frequency_min", "continuous_frequency_max",
    "reward_version", "disturbance_mix", "observation_version",
    "motor_vmax_rad_s", "motor_accel_rad_s2",
    "motor_vmax_jitter", "motor_accel_jitter",
)
ROBUST_PRESET = dict(initial_radius=.04, max_initial_speed=.10, kick_delta_v=.06,
                     kick_interval_min=1.0, kick_interval_max=2.5,
                     continuous_accel=.25, continuous_frequency_min=.5,
                     continuous_frequency_max=1.2, reward_version=2, disturbance_mix=1.,
                     observation_version=3)


def load_env_config(path: Path) -> EnvConfig:
    """Read a versioned camera-policy config; never migrate privileged-state runs."""
    from .env import BallPlateEnv

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported configuration schema in {path}")
    settings = dict(payload["env_config"])
    if "mode" not in settings:
        raise ValueError("Unsupported legacy checkpoint configuration: missing observation mode; explicit vision or pixels is required (no automatic migration)")
    # Missing additive disturbance fields retain EnvConfig's zero-force defaults.
    config = EnvConfig(**settings)
    if payload.get("observation_schema", {}).get("fields") != BallPlateEnv.schema(config):
        raise ValueError("Checkpoint observation schema mismatch")
    return config


def find_config(model_path: Path) -> Path:
    """Locate metadata for final checkpoints or ``best/best_model.zip``."""
    for directory in (model_path.parent, model_path.parent.parent):
        candidate = directory / "config.json"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No config.json alongside {model_path} or its parent directory")


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def add_scenario_arguments(parser: argparse.ArgumentParser) -> None:
    """Only scenario knobs may override checkpoint config; actor settings stay fixed."""
    for field in SCENARIO_FIELDS:
        parser.add_argument("--" + field.replace("_", "-"), type=int if field in ('reward_version', 'observation_version') else float, default=None,
                            help=f"override scenario {field} (SI units; checkpoint value otherwise)")


def apply_scenario_overrides(config: EnvConfig, args: argparse.Namespace) -> EnvConfig:
    """Apply the shared, allow-listed training/evaluation overrides with validation."""
    overrides = {field: getattr(args, field) for field in SCENARIO_FIELDS
                 if getattr(args, field, None) is not None}
    return replace(config, **overrides)

