"""Monte Carlo reward-to-go for HW4."""

import torch


def reward_to_go(rewards):
    """Compute undiscounted future returns for one complete episode."""
    returns = []
    total = 0.0

    # Work backward from the episode's final reward.
    for reward in reversed(rewards):
        total = total + float(reward)
        returns.append(total)

    # Restore the original chronological order.
    returns.reverse()

    return torch.tensor(returns, dtype=torch.float32)