"""Stochastic policy for HW4 Swimmer-v5."""

import math

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from nn_example import make_network


class StochasticPolicy(nn.Module):
    """Two-dimensional bounded Gaussian policy."""

    def __init__(self):
        super().__init__()

        #using neural-network implementation from example
        self.policy_network = make_network(output_size=2)

        # Learn the standard deviation of each action dimension.
        self.log_std = nn.Parameter(torch.full((2,), -0.5))

        # Suggested initialization from the instructions.
        for layer in self.policy_network:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)

        with torch.no_grad():
            self.policy_network[-1].weight.mul_(0.01)

    def forward(self, observations):
        """Return Gaussian means and standard deviations."""
        observations = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.log_std.device,
        )

        means = self.policy_network(observations)
        stds = self.log_std.clamp(-5.0, 1.0).exp()

        return means, stds

    def sample_action(self, observation, generator=None):
        """Sample an action and calculate its joint log probability."""
        means, stds = self(observation)

        with torch.no_grad():
            noise = torch.randn(
                means.shape,
                generator=generator,
                dtype=means.dtype,
                device=means.device,
            )

            pre_tanh = means + stds * noise
            action = torch.tanh(pre_tanh)

        # Correction for the tanh transformation.
        log_jacobian = 2 * (
            math.log(2.0) - pre_tanh - F.softplus(-2 * pre_tanh)
        )

        log_prob = (
            Normal(means, stds).log_prob(pre_tanh) - log_jacobian
        ).sum(dim=-1)

        return action, log_prob
