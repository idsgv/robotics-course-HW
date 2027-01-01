"""Collect complete episodes from Swimmer-v5."""

import torch


def collect_episode(env, policy, reset_seed, generator):
    observations = []
    actions = []
    log_probs = []
    rewards = []

    observation, _ = env.reset(seed=reset_seed)

    #Gymnasium automatically applies 1k steps limit
    while True:
        action, log_prob = policy.sample_action(observation, generator)

        #saves information needed later for REINFORCE.
        observations.append(observation.copy())
        actions.append(action.detach().cpu().numpy())
        log_probs.append(log_prob)

        # Execute the sampled action in the simulator.
        observation, reward, terminated, truncated, _ = env.step(
            actions[-1]
        )

        rewards.append(float(reward))

        if terminated or truncated:
            break

    return {
        "observations": observations,
        "actions": actions,
        "log_probs": log_probs,
        "rewards": rewards,
        "episode_return": sum(rewards),
        "episode_length": len(rewards),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }