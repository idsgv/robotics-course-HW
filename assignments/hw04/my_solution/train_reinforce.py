
"""Vanilla REINFORCE training for Swimmer-v5."""

import argparse
import csv
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from nn_policy import StochasticPolicy
from trajectory import collect_episode
from returns import reward_to_go

from evaluation import evaluate_policy


def reinforce_loss(episodes):
    """Average the summed policy-gradient losses over 10 episodes."""
    episode_losses = []

    for episode in episodes:
        returns = reward_to_go(episode["rewards"])
        log_probs = torch.stack(episode["log_probs"])

        episode_loss = -(log_probs * returns).sum()
        episode_losses.append(episode_loss)

    return torch.stack(episode_losses).mean()


def train(seed, num_updates=50):
    #reproducible initialization.
    if num_updates <= 0:
        raise ValueError("num_updates must be positive")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    policy = StochasticPolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.003)

    #separate random stream for action sampling.
    action_generator = torch.Generator().manual_seed(seed)

    #keep pilot experiments separate from required runs.
    suffix = "" if num_updates == 50 else f"_pilot_{num_updates}"
    name = f"reinforce_seed{seed}{suffix}"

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
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "method", "seed", "episode",
                    "environment_steps", "episode_length",
                    "episode_return", "elapsed_seconds",
                ],
            )
            writer.writeheader()

            for update in range(num_updates):
                episodes = []

                # Collect 10 fresh, complete episodes.
                for i in range(10):
                    episode_index = update * 10 + i

                    episode = collect_episode(
                        env,
                        policy,
                        reset_seed=seed * 1000 + episode_index,
                        generator=action_generator,
                    )
                    episodes.append(episode)

                    total_steps += episode["episode_length"]

                    writer.writerow({
                        "method": "reinforce",
                        "seed": seed,
                        "episode": episode_index + 1,
                        "environment_steps": total_steps,
                        "episode_length": episode["episode_length"],
                        "episode_return": episode["episode_return"],
                        "elapsed_seconds": time.perf_counter() - start_time,
                    })

                # One policy update per 10-episode batch.
                loss = reinforce_loss(episodes)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()

                print(
                    f"Update {update + 1}/{num_updates} | "
                    f"Steps: {total_steps} | "
                    f"Mean episode reward: "
                    f"{np.mean([e['episode_return'] for e in episodes]):.3f}"
                )

    finally:
        env.close()

    training_time = time.perf_counter() - start_time
    print(f"Training time: {training_time:.2f}s")
    with (log_dir / f"{name}_runtime.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["seed", "training_steps", "policy_updates", "training_seconds",])
        writer.writerow([seed, total_steps, num_updates, training_time,])

    # Save the policy after its final update.
    torch.save(
        policy.state_dict(),
        checkpoint_dir / f"{name}.pt",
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
