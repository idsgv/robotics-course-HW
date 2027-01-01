import gymnasium as gym
import torch

from nn_policy import StochasticPolicy
from trajectory import collect_episode

with torch.no_grad(), gym.make("Swimmer-v5", render_mode="human", width=1280, height=720, default_camera_config={"type": 1, "trackbodyid": 1, "distance": 6.0, "elevation": -60}) as env:

    for method in ("reinforce", "baseline"):

        print("Playing", method, flush=True)

        policy = StochasticPolicy()

        path = f"build/hw04/{method}_seed0.pt"

        policy.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )

        episode = collect_episode(
            env, policy.eval(), 30000,
            torch.Generator().manual_seed(40000)
        )

        print("Return", round(episode["episode_return"], 3), flush=True)
