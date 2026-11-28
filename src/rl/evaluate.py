"""Evaluate RL, PID, or zero tilt on identical seeded simulation episodes."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np

from src.pid.ball_pid import BallPIDController
from src.inverse_kinematics.acceleration_mapping import normal_for_acceleration
from .env import BallPlateEnv
from .config import (EVAL_SEED_OFFSET, SCHEMA_VERSION, SCENARIO_FIELDS,
                    add_scenario_arguments, apply_scenario_overrides,
                    find_config, load_env_config, positive_int)


def pid_action(env: BallPlateEnv, pid: BallPIDController, info: dict) -> np.ndarray:
    """Use camera-feedback PID in plate coordinates, then map to world tilt.

    The camera-reported velocity is passed in explicitly so the baseline
    reacts to the same velocity signal the policy observes.
    """
    # Fixed nominal-plane camera calibration, no live pose or true ball state.
    if not env.camera.valid:return np.zeros(2,dtype=np.float32)
    xy=env.camera.pixel_to_world@env.camera.measured_xy
    velocity=env.camera.pixel_to_world@env.camera.measured_velocity
    feedback=pid.update(xy,info['sim_time'],velocity_xy=velocity)
    world_acceleration=np.array((*feedback.acceleration_xy,0.))
    max_tilt = math.radians(env.config.max_tilt_deg)
    normal = normal_for_acceleration(world_acceleration[:2], max_tilt)
    length = float(np.linalg.norm(normal[:2]))
    if length < 1e-12:
        return np.zeros(2, dtype=np.float32)
    magnitude = math.atan2(length, float(normal[2])) / max_tilt
    return np.asarray(normal[:2] / length * min(magnitude, 1.0), dtype=np.float32)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="PPO checkpoint (required for rl)")
    parser.add_argument("--controller", choices=("rl", "pid", "zero"), default="rl")
    parser.add_argument("--episodes", type=positive_int, default=10)
    parser.add_argument("--output", type=Path, default=Path("src/rl/evaluation"))
    parser.add_argument("--render", action="store_true",
                        help="save the terminal RGB frame of each episode as PNG (headless)")
    parser.add_argument("--seed", type=int, default=EVAL_SEED_OFFSET)
    parser.add_argument('--mode',choices=('vision','pixels'),default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", type=Path,
                        help="run config.json, useful for PID/zero comparisons; otherwise inferred from model")
    parser.add_argument('--kp', type=float, help='PID gain override; default: run expert gain or 4.0')
    parser.add_argument('--ki', type=float, help='PID gain override; default: run expert gain or 0.0')
    parser.add_argument('--kd', type=float, help='PID gain override; default: run expert gain or 2.0')
    add_scenario_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.controller == "rl" and args.model is None:
        parser.error("--model is required for --controller rl")
    if args.seed < 0 or args.seed + args.episodes >= 2**32:
        parser.error("episode seeds must be within [0, 2**32)")
    if args.model is None and args.config is None:
        parser.error('--config or --model is required so baselines use an explicit run scenario')
    try:
        config_path = args.config or find_config(args.model)
        config = load_env_config(config_path)
        config = apply_scenario_overrides(config, args)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.mode and config.mode!=args.mode:parser.error('Checkpoint/config mode mismatch')
    payload = json.loads(config_path.read_text(encoding='utf-8'))
    expert_gains = payload.get('training', {}).get('expert_gains', {})
    pid_gains = {name: getattr(args, name) if getattr(args, name) is not None
                 else float(expert_gains.get(name, default))
                 for name, default in [('kp', 4.0), ('ki', 0.0), ('kd', 2.0)]}
    if not all(math.isfinite(value) for value in pid_gains.values()):
        parser.error('PID gains must be finite')
    model = None
    if args.controller == "rl":
        from stable_baselines3 import PPO
        model = PPO.load(str(args.model), device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "metrics.json"
    if report_path.exists():
        parser.error("output already contains metrics.json; choose a new directory")
    env = BallPlateEnv(config=config, render_mode="rgb_array" if args.render else None)
    episodes = []
    try:
        # Checkpoint config is the final scenario, not the last training stage.
        env.set_difficulty(1.0)
        for index in range(args.episodes):
            seed = args.seed + index
            obs, info = env.reset(seed=seed)
            pid = BallPIDController(**pid_gains,
                                    max_tilt_deg=config.max_tilt_deg)
            rewards, errors, speeds = [], [], []
            reward_components = {}
            stable_steps = stable_run = longest_stable = 0
            saturated_steps = 0
            ik_rejections = 0
            terminated = truncated = False
            # A malformed environment must not turn evaluation into an unbounded loop.
            step_limit = math.ceil(config.episode_seconds / config.control_dt) + 1
            for _ in range(step_limit):
                if model is not None:
                    action, _ = model.predict(obs, deterministic=True)
                elif args.controller == "pid":
                    action = pid_action(env, pid, info)
                else:
                    action = np.zeros(2, dtype=np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                rewards.append(float(reward))
                errors.append(float(info["ball_error_m"]))
                speeds.append(float(info["ball_speed_m_s"]))
                ik_rejections += int(info["ik_rejected"])
                # A saturated action means the policy is asking for maximum
                # tilt; persistent saturation is a sign the policy cannot
                # modulate its effort rather than a sign of good tracking.
                saturated_steps += int(float(np.linalg.norm(action)) > .95)
                for name, value in info.get('reward_terms', {}).items():
                    reward_components[name] = reward_components.get(name, 0.) + float(value)
                stable = info['ball_error_m'] <= .01 and info['ball_speed_m_s'] <= .03
                stable_steps += int(stable)
                stable_run = stable_run + 1 if stable else 0
                longest_stable = max(longest_stable, stable_run)
                if terminated or truncated:
                    break
            if not (terminated or truncated):
                raise RuntimeError("Environment exceeded its configured episode horizon")
            episode = {
                "episode": index, "seed": seed, "steps": len(rewards),
                "duration_s": len(rewards) * config.control_dt,
                "return": float(sum(rewards)),
                "mean_error_m": float(np.mean(errors)),
                "rms_error_m": float(np.sqrt(np.mean(np.square(errors)))),
                "max_error_m": float(max(errors)), "final_error_m": errors[-1],
                "rms_speed_m_s": float(np.sqrt(np.mean(np.square(speeds)))),
                "stable_fraction": stable_steps / len(rewards),
                "saturated_fraction": saturated_steps / len(rewards),
                "longest_stable_s": longest_stable * config.control_dt,
                "disturbance_mode": info.get('disturbance_mode', 'combined'),
                "reward_version": config.reward_version,
                "reward_components": reward_components,
                "mean_speed_m_s": float(np.mean(speeds)),
                "max_speed_m_s": float(max(speeds)),
                "failure": info["failure"], "terminated": bool(terminated),
                "truncated": bool(truncated), "ik_rejections": ik_rejections,
                "difficulty": float(info["difficulty"]),
                "kick_count": int(info["kick_count"]),
                "last_kick_delta_v": info["last_kick_delta_v"],
                "last_kick_time": info["last_kick_time"],
            }
            if args.render:
                from PIL import Image
                frame_path = args.output / f"episode_{index:04d}.png"
                Image.fromarray(env.render()).save(frame_path)
                episode["terminal_frame"] = frame_path.name
            episodes.append(episode)
        report = {
            "schema_version": SCHEMA_VERSION, "controller": args.controller,
            "model": str(args.model) if args.model else None,
            "env_config": asdict(config),
            "scenario": {"difficulty": 1.0,
                         **{field: getattr(config, field) for field in SCENARIO_FIELDS}},
            "pid_gains": pid_gains if args.controller == "pid" else None,
            "config_path": str(config_path),
            "summary": {
                "episodes": len(episodes),
                "mean_return": float(np.mean([e["return"] for e in episodes])),
                "mean_error_m": float(np.mean([e["mean_error_m"] for e in episodes])),
                "rms_error_m": float(np.sqrt(
                    sum(e["rms_error_m"] ** 2 * e["steps"] for e in episodes)
                    / sum(e["steps"] for e in episodes))),
                "reward_version": config.reward_version,
                "rms_speed_m_s": float(np.sqrt(sum(e['rms_speed_m_s']**2*e['steps'] for e in episodes) / sum(e['steps'] for e in episodes))),
                "stable_fraction": sum(e['stable_fraction']*e['steps'] for e in episodes) / sum(e['steps'] for e in episodes),
                "mean_longest_stable_s": float(np.mean([e['longest_stable_s'] for e in episodes])),
                "saturated_fraction": sum(e['saturated_fraction']*e['steps'] for e in episodes) / sum(e['steps'] for e in episodes),
                "failure_count": sum(e["failure"] is not None for e in episodes),
                "failure_rate": sum(e["failure"] is not None for e in episodes) / len(episodes),
                "ik_rejections": sum(e["ik_rejections"] for e in episodes),
                "kick_count": sum(e["kick_count"] for e in episodes),
                "mean_kick_count": float(np.mean([e["kick_count"] for e in episodes])),
            },
            "episodes": episodes,
        }
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(report["summary"], indent=2))
        print(f"Saved evaluation to {report_path.resolve()}")
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
