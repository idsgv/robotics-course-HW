"""Evaluate a stochastic Swimmer-v5 policy."""

import csv
import statistics
import time
from pathlib import Path

import gymnasium as gym
import torch

from trajectory import collect_episode


def evaluate_policy(policy, seed, name, stage):
    env = gym.make("Swimmer-v5")

    # Separate from training; same evaluation randomness across methods.
    generator = torch.Generator().manual_seed(seed + 40000)

    was_training = policy.training
    policy.eval()
    episodes = []
    start_time = time.perf_counter()

    try:
        with torch.no_grad():
            for reset_seed in range(30000, 30010):
                episode = collect_episode(
                    env, policy, reset_seed, generator
                )
                episodes.append(episode)
    finally:
        env.close()
        policy.train(was_training)

    elapsed = time.perf_counter() - start_time
    returns = [e["episode_return"] for e in episodes]

    mean_return = statistics.mean(returns)
    std_return = statistics.stdev(returns)

    log_dir = Path("assignments/hw04/my_solution/logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    with (log_dir / f"{name}_{stage}_evaluation.csv").open(
        "w", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "reset_seed", "episode_return", "episode_length"
        ])

        for reset_seed, episode in zip(range(30000, 30010), episodes):
            writer.writerow([
                reset_seed,
                episode["episode_return"],
                episode["episode_length"],
            ])

    print(
        f"{stage.capitalize()} evaluation | "
        f"Mean: {mean_return:.3f} | "
        f"Sample std: {std_return:.3f} | "
        f"Time: {elapsed:.2f}s"
    )

    # Save evaluation statistics for the final report.
    summary_path = log_dir / f"{name}_{stage}_summary.csv"

    with summary_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "seed", "stage", "mean_return",
            "sample_std", "evaluation_seconds"
        ])
        writer.writerow([
            seed, stage, mean_return, std_return, elapsed
        ])


    return mean_return, std_return, elapsed