"""Search PID gains in the current MuJoCo model, without moving hardware.

Example: python -m src.pid.finetune_pid --samples 8 --duration 3
Observations use simulated ground truth at 30 Hz, not the rendered camera.
"""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

from src.pid.ball_pid import BallPIDController
from src.inverse_kinematics.acceleration_mapping import normal_for_acceleration
from src.inverse_kinematics.inv_kinematics import InverseKinematics
from src.inverse_kinematics.plate_frame import PlateFrame
from src.simulation.ball_state import initialize_ball_state
from src.simulation.controller import MuJoCoController


ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / 'mujoco_components/robot/scene.xml'
ROBOT = ROOT / 'mujoco_components/robot/robot.xml'


@dataclass(frozen=True)
class Scenario:
    offset: tuple
    velocity: tuple


# Fixed and reproducible: validation cases are never used to select gains.
TRAIN = (Scenario((0.02, 0), (0, 0)), Scenario((-0.02, 0.01), (0.04, -0.02)),
         Scenario((0, -0.02), (0, 0.04)))
VALIDATION = (Scenario((0.015, 0.015), (-0.03, 0.02)),
              Scenario((-0.015, -0.015), (0.02, 0.03)))


def candidates(samples, seed):
    """Generate baseline and deterministic random gains (kp, ki, kd)."""
    rng = np.random.default_rng(seed)
    yield (8.0, 0.0, 2.8)  # Current main_sim.py baseline.
    for _ in range(samples):
        yield (float(rng.uniform(0.5, 18.0)), float(rng.uniform(0, 2.0)),
               float(rng.uniform(0.1, 6.0)))


def evaluate(model, ik, gains, scenario, *, duration=3.0, hz=30.0,
             height=0.070, speed=1.0, max_tilt_deg=5.0):
    """Return a simulation score; failure incurs a time-scaled penalty.

    A single failure reason is retained for inspection. Ground-truth position
    bypasses camera rendering and must not be mistaken for a camera benchmark.
    """
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    controller = MuJoCoController(model, ik)
    frame = PlateFrame(model)
    target = ik.solve((0, 0, 1), height,
                      feasibility=lambda pose: controller.feasibility(pose, data))
    candidate = controller.reconstruct(target, data)
    mujoco.mj_copyData(data, model, candidate)
    controller.stop(data)
    initialize_ball_state(model, data, frame, scenario.offset, scenario.velocity)
    ball = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'ball')
    pid = BallPIDController(kp=gains[0], ki=gains[1], kd=gains[2],
                            max_tilt_deg=max_tilt_deg)
    desired = target.angles.copy()
    next_control = 0.0
    error_sq = 0.0
    samples = 0
    max_error = 0.0
    failure = None
    try:
        while data.time < duration:
            mujoco.mj_forward(model, data)
            controller.monitor(data)
            origin, rotation = frame.update(model, data)
            relative = rotation.T @ (data.xpos[ball] - origin)
            if not np.all(np.isfinite(relative)):
                raise ValueError('nonfinite ball position')
            if relative[2] < -0.01:
                raise ValueError('ball fell below plate')
            if data.time + 1e-12 >= next_control:
                error = float(np.linalg.norm(relative[:2]))
                error_sq += error * error
                samples += 1
                max_error = max(max_error, error)
                feedback = pid.update(relative[:2], data.time)
                acceleration = (rotation[:, 0] * feedback.acceleration_xy[0]
                                + rotation[:, 1] * feedback.acceleration_xy[1])
                normal = normal_for_acceleration(acceleration[:2], pid.max_tilt_rad)
                previous = controller.measured_angles(data)
                current = rotation[:, 2]
                # Match the incremental feasibility checks used by camera_control.
                for fraction in np.linspace(0.25, 1.0, 4):
                    path = (1 - fraction) * current + fraction * normal
                    path /= np.linalg.norm(path)
                    target = ik.solve(path, height, previous_angles=previous,
                                      feasibility=lambda pose: controller.feasibility(pose, data))
                    previous = target.angles
                desired = target.angles.copy()
                next_control = data.time + 1 / hz
            controller.command(data, desired, speed)
            mujoco.mj_step(model, data)
    except (ValueError, FloatingPointError) as error:
        failure = str(error)
    # Penalize incomplete episodes heavily, so falling early cannot win by
    # accumulating fewer errors. RMSE is calculated only for observed samples.
    rmse = math.sqrt(error_sq / samples) if samples else float('inf')
    score = rmse + (1.0 + max(0.0, duration - data.time) if failure else 0.0)
    return {'score': score, 'rmse_m': rmse, 'max_error_m': max_error,
            'elapsed_s': float(data.time), 'failure': failure}


def run_suite(model, ik, gains, scenarios, **kwargs):
    results = [evaluate(model, ik, gains, scenario, **kwargs) for scenario in scenarios]
    return float(np.mean([r['score'] for r in results])), results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=8, help='Random candidates in addition to baseline')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--duration', type=float, default=3.0, help='Seconds per scenario')
    parser.add_argument('--hz', type=float, default=30.0, help='Controller updates per simulated second')
    args = parser.parse_args(argv)
    if args.samples < 0 or not math.isfinite(args.duration) or args.duration <= 0 or not math.isfinite(args.hz) or args.hz <= 0:
        parser.error('samples must be nonnegative; duration and hz must be positive finite values')
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    ik = InverseKinematics.from_xml(ROBOT)
    print('Ground-truth MuJoCo observations; no camera or hardware. Lower score is better.', flush=True)
    best = None
    for gains in candidates(args.samples, args.seed):
        score, results = run_suite(model, ik, gains, TRAIN, duration=args.duration, hz=args.hz)
        failed = sum(r['failure'] is not None for r in results)
        print(f'kp={gains[0]:.5f} ki={gains[1]:.5f} kd={gains[2]:.5f} score={score:.6f} failures={failed}/{len(results)}', flush=True)
        if best is None or score < best[0]:
            best = (score, gains, results)
    score, gains, results = best
    print(f'Best training: kp={gains[0]:.6f} ki={gains[1]:.6f} kd={gains[2]:.6f}', flush=True)
    validation_score, validation = run_suite(model, ik, gains, VALIDATION, duration=args.duration, hz=args.hz)
    baseline_score, baseline = run_suite(model, ik, (8.0, 0.0, 2.8), VALIDATION, duration=args.duration, hz=args.hz)
    for label, score, results in (('best validation', validation_score, validation),
                                  ('baseline validation', baseline_score, baseline)):
        print(f'{label}: score={score:.6f}', flush=True)
        for index, result in enumerate(results, 1):
            print(f'  case {index}: rmse={result["rmse_m"]:.6f}m max={result["max_error_m"]:.6f}m elapsed={result["elapsed_s"]:.3f}s failure={result["failure"]}', flush=True)
    if any(r['failure'] for r in best[2] + validation):
        print('Candidate failed at least one scenario; do not apply it without resolving the failures.', flush=True)
    else:
        print('For camera review only: python main_sim.py --camera-control '
              f'--kp {gains[0]:.6f} --ki {gains[1]:.6f} --kd {gains[2]:.6f}', flush=True)


if __name__ == '__main__':
    main()
