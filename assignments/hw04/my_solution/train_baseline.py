"""REINFORCE with a learned value baseline for Swimmer-v5."""

import argparse
import csv
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from nn_example import make_network
from nn_policy import StochasticPolicy
from trajectory import collect_episode
from returns import reward_to_go

from evaluation import evaluate_policy


def update_batch(episodes, policy, value_network,
                 policy_optimizer, value_optimizer):
    # Compute Monte Carlo returns independently for each episode.
    returns = [reward_to_go(e["rewards"]) for e in episodes]
    targets = torch.cat(returns)

    observations = torch.tensor(
        np.concatenate([e["observations"] for e in episodes]),
        dtype=torch.float32,
    )

    # Baselines must be computed BEFORE training the value network.
    with torch.no_grad():
        baselines = value_network(observations).squeeze(-1)
        baselines = baselines.split([len(r) for r in returns])

    # One REINFORCE actor update, using advantage = return - baseline.
    losses = []
    for episode, G, V in zip(episodes, returns, baselines):
        log_probs = torch.stack(episode["log_probs"])
        losses.append(-(log_probs * (G - V)).sum())

    policy_loss = torch.stack(losses).mean()

    policy_optimizer.zero_grad()
    policy_loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0, error_if_nonfinite=True)
    policy_optimizer.step()

    # Twenty critic updates, fitting Monte Carlo returns with MSE.
    for _ in range(20):
        predictions = value_network(observations).squeeze(-1)
        value_loss = torch.nn.functional.mse_loss(predictions, targets)

        value_optimizer.zero_grad()
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(value_network.parameters(), 10.0, error_if_nonfinite=True)
        value_optimizer.step()

    with torch.no_grad():
        predictions = value_network(observations).squeeze(-1)
        final_value_loss = torch.nn.functional.mse_loss(predictions, targets)

    return final_value_loss.item()


def train(seed, num_updates=50):
    if num_updates <= 0:
        raise ValueError("num_updates must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    # Initialize the policy first to match vanilla REINFORCE.
    policy = StochasticPolicy()
    value_network = make_network(output_size=1)

    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)
    value_optimizer = torch.optim.Adam(value_network.parameters(), lr=0.01)

    # Independent action-sampling generator.
    action_generator = torch.Generator().manual_seed(seed)

    suffix = "" if num_updates == 50 else f"_pilot_{num_updates}"
    name = f"baseline_seed{seed}{suffix}"

    log_dir = Path("assignments/hw04/my_solution/logs")
    checkpoint_dir = Path("build/hw04")
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Evaluate the initial, untrained policy.
    evaluate_policy(policy, seed, name, "initial")

    env = gym.make("Swimmer-v5")
    total_steps = 0
    start_time = time.perf_counter()

    try:
        with (log_dir / f"{name}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([
                "method", "seed", "episode", "environment_steps",
                "episode_length", "episode_return", "elapsed_seconds",
            ])

            for update in range(num_updates):
                episodes = []

                for i in range(10):
                    episode_index = update * 10 + i

                    episode = collect_episode(
                        env, policy,
                        reset_seed=seed * 1000 + episode_index,
                        generator=action_generator,
                    )
                    episodes.append(episode)
                    total_steps += episode["episode_length"]

                    writer.writerow([
                        "baseline", seed, episode_index + 1,
                        total_steps, episode["episode_length"],
                        episode["episode_return"],
                        time.perf_counter() - start_time,
                    ])

                value_loss = update_batch(
                    episodes, policy, value_network,
                    policy_optimizer, value_optimizer,
                )

                mean_reward = np.mean([
                    e["episode_return"] for e in episodes
                ])
                print(
                    f"Update {update + 1}/{num_updates} | "
                    f"Steps: {total_steps} | "
                    f"Mean reward: {mean_reward:.3f} | "
                    f"Value loss: {value_loss:.3f}"
                )
    finally:
        env.close()
    
    training_time = time.perf_counter() - start_time
    print(f"Training time: {training_time:.2f}s")
    with (log_dir / f"{name}_runtime.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "training_steps", "policy_updates", "training_seconds",])
        writer.writerow([seed, total_steps, num_updates, training_time,])

    torch.save(
        policy.state_dict(), checkpoint_dir / f"{name}.pt"
    )
    torch.save(
        value_network.state_dict(),
        checkpoint_dir / f"{name}_value.pt",
    )
    # Evaluate the policy after its final training update.
    evaluate_policy(policy, seed, name, "final")

    print(f"Training complete: {total_steps} environment steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--updates", type=int, default=50)
    args = parser.parse_args()

    train(args.seed, args.updates)
