"""Pretrain a PPO actor to imitate the PID expert, then fine-tune with PPO.

The expert reads exactly the camera features the actor observes, so imitation
targets are reproducible from the actor's own observation. The imitation stage
gives the policy a competent baseline immediately; the PPO stage can then
improve on it where the expert is only locally optimal (braking, saturation
avoidance, delay compensation).

Simulation only; never opens a camera or serial port.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F


def collect_expert_dataset(env, expert, episodes, seed, min_valid_fraction=0.0):
    """Roll out the expert and record (observation, expert action) pairs.

    Only observations the actor would actually receive are recorded, so the
    imitation targets never depend on privileged simulator state.
    """
    observations, actions = [], []
    for index in range(episodes):
        episode_seed = seed + index
        observation, _ = env.reset(seed=episode_seed)
        expert.reset()
        for _ in range(int(round(env.config.episode_seconds / env.config.control_dt)) + 1):
            rows = env.camera.vision().reshape(-1, 6)
            features = rows[-1]
            action = expert.action(features, env.data.time)
            observations.append(np.asarray(observation, dtype=np.float32).copy())
            actions.append(np.asarray(action, dtype=np.float32).copy())
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    if not observations:
        raise RuntimeError('Expert collected no transitions')
    if min_valid_fraction > 0:
        # The camera rows are the first frame_stack*6 values of the v3
        # observation; the valid flag is the fifth entry of each row.
        rows = np.stack(observations)[:, :env.config.frame_stack * 6]
        rows = rows.reshape(-1, env.config.frame_stack, 6)
        valid = float(np.mean(rows[:, :, 4] > 0.5))
        if valid < min_valid_fraction:
            raise RuntimeError(f'Only {valid:.1%} of expert samples had valid detections')
    return np.stack(observations), np.stack(actions)


def _policy_mean(distribution):
    """Return the actor's mean action tensor for a diagonal Gaussian."""
    inner = getattr(distribution, 'distribution', None)
    mean = getattr(inner, 'mean', None)
    if mean is None:
        raise RuntimeError('Unsupported action distribution; cannot read its mean')
    if not isinstance(mean, torch.Tensor):
        mean = torch.as_tensor(np.asarray(mean))
    return mean


def pretrain_imitation(model, env, expert, dataset, batch_size, epochs, learning_rate,
                       seed, val_fraction=0.1):
    """Fit the actor to the expert actions with a supervised loss.

    The actor's Gaussian mean is regressed onto the expert action. Optimizing
    the log-probability directly lets the standard deviation collapse toward
    zero and blow the loss up, so the mean is regressed instead and the
    log-standard-deviation is held fixed for the imitation stage; PPO then
    learns its own entropy level.
    """
    import torch.nn.functional as F

    observations, actions = dataset
    generator = np.random.default_rng(seed)
    order = generator.permutation(len(observations))
    split = int(len(order) * (1.0 - val_fraction))
    train_index, val_index = order[:split], order[split:]
    if len(train_index) == 0 or len(val_index) == 0:
        train_index, val_index = order, order

    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    train_obs = torch.as_tensor(observations[train_index])
    train_actions = torch.as_tensor(actions[train_index])
    val_obs = torch.as_tensor(observations[val_index])
    val_actions = torch.as_tensor(actions[val_index])

    # Hold the exploration width fixed while imitating the expert.
    log_std_backup = {}
    for name, parameter in policy.named_parameters():
        if 'log_std' in name:
            log_std_backup[name] = parameter.detach().clone()
            parameter.requires_grad_(False)

    history = []
    try:
        for epoch in range(epochs):
            policy.train()
            shuffled = generator.permutation(len(train_obs))
            losses = []
            for start in range(0, len(shuffled), batch_size):
                index = shuffled[start:start + batch_size]
                distribution = policy.get_distribution(train_obs[index])
                predicted = _policy_mean(distribution)
                loss = F.mse_loss(predicted, train_actions[index])
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in policy.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                losses.append(float(loss.item()))
            policy.eval()
            with torch.no_grad():
                distribution = policy.get_distribution(val_obs)
                predicted = _policy_mean(distribution)
                val_loss = float(F.mse_loss(predicted, val_actions).item())
                error = torch.linalg.norm(predicted - val_actions, dim=-1)
                val_accuracy = float((error < .05).float().mean().item())
            history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)) if losses else 0.,
                            'val_loss': val_loss, 'val_within_0.05': val_accuracy})
            print(f'Imitation epoch {epoch + 1}/{epochs}: train_loss={history[-1]["train_loss"]:.5f} '
                  f'val_loss={val_loss:.5f} val_within_0.05={val_accuracy:.1%}', flush=True)
    finally:
        for name, parameter in policy.named_parameters():
            if name in log_std_backup:
                parameter.requires_grad_(True)
    return history


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('vision', 'pixels'), default='vision')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1_000_000, help='PPO fine-tune transitions')
    parser.add_argument('--imitation-episodes', type=int, default=200)
    parser.add_argument('--imitation-epochs', type=int, default=60)
    parser.add_argument('--imitation-batch-size', type=int, default=256)
    parser.add_argument('--imitation-lr', type=float, default=3e-4)
    parser.add_argument('--n-steps', type=int, default=1024)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--eval-freq', type=int, default=10000)
    parser.add_argument('--eval-episodes', type=int, default=10)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--kp', type=float, default=4.0)
    parser.add_argument('--kd', type=float, default=2.0)
    parser.add_argument('--ki', type=float, default=0.0)
    parser.add_argument('--reward-version', type=int, default=3,
                        help='Reward version for training (1, 2 or 3; default 3)')
    parser.add_argument('--expert-overrides', default='', help='JSON scenario overrides for the expert env')
    return parser


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.steps <= 0 or args.imitation_episodes <= 0 or args.imitation_epochs <= 0:
        parser.error('steps, imitation-episodes and imitation-epochs must be positive')
    if args.imitation_batch_size < 2 or args.batch_size < 2:
        parser.error('batch sizes must be at least 2')

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import DummyVecEnv
    import torch

    from .config import EnvConfig
    from .env import BallPlateEnv
    from .pid_expert import PIDExpert
    from .config import ROBUST_PRESET, EVAL_SEED_OFFSET

    set_random_seed(args.seed)
    torch.set_num_threads(1)

    # The expert collects data in the same hard scenario the policy will face.
    scenario = dict(ROBUST_PRESET)
    scenario.update({'observation_version': 3, 'reward_version': args.reward_version, 'disturbance_mix': 1.})
    if args.expert_overrides:
        scenario.update(json.loads(args.expert_overrides))
    config = EnvConfig(mode=args.mode, **scenario)

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'config.json').exists() or (output / 'final_model.zip').exists():
        parser.error('output already contains a run; choose a new directory')

    expert_env = BallPlateEnv(config=config)
    try:
        expert_env.set_difficulty(1.0)
        # The camera Jacobian is computed during reset.
        expert_env.reset(seed=args.seed + 7)
        expert = PIDExpert(config, expert_env.camera.pixel_to_world,
                           kp=args.kp, kd=args.kd, ki=args.ki)
        print(f'Collecting expert dataset: {args.imitation_episodes} episodes', flush=True)
        started = time.monotonic()
        observations, actions = collect_expert_dataset(
            expert_env, expert, args.imitation_episodes, args.seed + 7)
        print(f'Collected {len(observations)} transitions in {time.monotonic() - started:.1f}s',
              flush=True)
    finally:
        expert_env.close()

    train_env = DummyVecEnv([lambda: Monitor(BallPlateEnv(config=config))])
    eval_env = DummyVecEnv([lambda: Monitor(BallPlateEnv(config=config))])
    train_env.seed(args.seed)
    eval_env.seed(args.seed + EVAL_SEED_OFFSET)
    eval_env.env_method('set_difficulty', 1.0)
    try:
        model = PPO('MultiInputPolicy' if config.mode == 'pixels' else 'MlpPolicy', train_env,
                    n_steps=args.n_steps, batch_size=args.batch_size, seed=args.seed,
                    device=args.device, verbose=1,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])))
        history = pretrain_imitation(model, train_env.envs[0].env,
                                     expert, (observations, actions),
                                     args.imitation_batch_size, args.imitation_epochs,
                                     args.imitation_lr, args.seed)
        model.save(str(output / 'imitation_model.zip'))

        # PPO fine-tuning starts from the full-difficulty distribution. The
        # imitation stage already handled the easy part of the curriculum.
        protocol = {'enabled': False, 'evaluation_difficulty': 1.0}
        train_env.env_method('set_difficulty', 1.0)

        evaluation = EvalCallback(eval_env, best_model_save_path=str(output / 'best'),
                                  eval_freq=args.eval_freq, n_eval_episodes=args.eval_episodes,
                                  deterministic=True, verbose=1)
        model.learn(total_timesteps=args.steps, callback=evaluation,
                    progress_bar=False, reset_num_timesteps=True)
        model.save(str(output / 'final_model.zip'))

        metadata = {
            'schema_version': 1,
            'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'algorithm': 'PPO',
            'env_config': asdict(config),
            'observation_schema': {'space': str(train_env.observation_space),
                                   'fields': BallPlateEnv.schema(config)},
            'action_schema': {'shape': [2], 'meaning': 'normalized tilt vector; unit disk',
                              'max_tilt_deg': config.max_tilt_deg},
            'training': {
                'pretraining': 'pid_imitation_then_ppo',
                'imitation_episodes': args.imitation_episodes,
                'imitation_epochs': args.imitation_epochs,
                'imitation_history': history,
                'expert_gains': {'kp': args.kp, 'kd': args.kd, 'ki': args.ki},
                'requested_steps': args.steps, 'n_envs': 1, 'seed': args.seed,
                'eval_seed': args.seed + EVAL_SEED_OFFSET,
                'n_steps': model.n_steps, 'batch_size': model.batch_size,
                'device': str(model.device), 'resume': None,
                'eval_freq': args.eval_freq, 'eval_episodes': args.eval_episodes,
                'initial_num_timesteps': 0, 'curriculum': protocol,
            },
        }
        (output / 'config.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        print(f'Saved run to {output}', flush=True)
    finally:
        train_env.close()
        eval_env.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
