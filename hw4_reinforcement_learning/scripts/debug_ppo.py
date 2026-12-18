"""Headless entry point so the debugger can stop inside the PPO TODOs.

scripts/train_ppo.py collects 2048 environment steps before the first update.
This driver skips MuJoCo. It calls select_action on one fake observation, then
update on a four-step fake rollout, so both TODO sites in exercises/ex3_ppo.py
are reachable.

Set a breakpoint on an executable line, not on a comment. The assignment lines
`action = ...` and `kl = ...` will bind.

    exercises/ex3_ppo.py
        select_action:          action = ...
        compute_kl_mean:        kl_per_dim = ...
        compute_surrogate_loss: ratio = ...
        compute_value_loss:     value_loss_unclipped = ...
        compute_entropy_loss:   return ...
        update:                 kl = ...

Implement select_action first. The training script cannot store a rollout
without it. The four loss helpers are independent, and update only calls them.
"""

import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from exercises.ex3_ppo import PPOAgent
from rl.buffers import RolloutBatch

OBS_DIM = 19
ACT_DIM = 6


def fake_rollout(n_steps: int, device: torch.device) -> RolloutBatch:
    return RolloutBatch(
        obs=torch.zeros(n_steps, OBS_DIM, device=device),
        act=torch.zeros(n_steps, ACT_DIM, device=device),
        logp=torch.zeros(n_steps, device=device),
        mu=torch.zeros(n_steps, ACT_DIM, device=device),
        std=torch.ones(n_steps, ACT_DIM, device=device),
        val=torch.zeros(n_steps, device=device),
        ret=torch.zeros(n_steps, device=device),
        adv=torch.zeros(n_steps, device=device),
    )


def main() -> None:
    device = torch.device("cpu")
    n_steps = 4
    agent = PPOAgent(
        obs_dim=OBS_DIM,
        act_dim=ACT_DIM,
        hidden_sizes=[32, 32],
        n_steps=n_steps,
        mini_batch_size=2,
        n_epochs=1,
        device=device,
    )
    obs = torch.zeros(1, OBS_DIM, device=device)
    print(f"obs shape={tuple(obs.shape)} action_dim={ACT_DIM}")
    print("Stopping inside PPOAgent.select_action. Implement that TODO, then continue.")
    action, action_clipped, value, logp, mu, std = agent.select_action(obs)
    print(
        "select_action returned",
        type(action).__name__,
        type(value).__name__,
    )

    print("Stopping inside PPOAgent.update. The loss TODOs run from here.")
    stats = agent.update(fake_rollout(n_steps, device))
    print(
        "update stats",
        f"kl={stats.mean_kl}",
        f"surrogate={stats.mean_surrogate_loss}",
        f"value={stats.mean_value_loss}",
        f"entropy={stats.mean_entropy}",
    )


if __name__ == "__main__":
    main()
