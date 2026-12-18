"""Headless entry point so the debugger can stop inside the train.py TODOs.

scripts/train.py does not reach train_one_epoch until the hyperparameters,
the model constructor, and the optimizer in main() are filled in. This driver
loads one batch from the processed demonstrations and calls train_one_epoch
and evaluate directly, with the same tensor shapes main() would pass.

Set a breakpoint on the line
    states, action_chunks = batch
inside train_one_epoch (and the same line inside evaluate) before launching.
The TODO comments themselves are not executable, so a breakpoint placed only
on the comment will not bind.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from hw3.dataset import Normalizer, SO100ChunkDataset, load_zarr
from hw3.model import ObstaclePolicy
from train import evaluate, train_one_epoch

ROOT = Path(__file__).resolve().parent.parent
ZARR = ROOT / "datasets/processed/single_cube/processed_ee_xyz.zarr"
STATE_KEYS = ["state_ee_xyz", "state_gripper", "state_cube", "state_obstacle"]
ACTION_KEYS = ["action_ee_xyz", "action_gripper"]
CHUNK_SIZE = 16
BATCH_SIZE = 8


def main() -> None:
    if not ZARR.exists():
        raise SystemExit(
            "No processed dataset at "
            f"{ZARR}.\n"
            "From hw3_imitation_learning, run:\n"
            "  python scripts/compute_actions.py --action-space ee"
        )

    states, actions, episode_ends = load_zarr(
        ZARR,
        state_keys=STATE_KEYS,
        action_keys=ACTION_KEYS,
    )
    normalizer = Normalizer.from_data(states, actions)
    dataset = SO100ChunkDataset(
        states,
        actions,
        episode_ends,
        chunk_size=CHUNK_SIZE,
        normalizer=normalizer,
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    device = torch.device("cpu")

    model = ObstaclePolicy(
        state_dim=int(states.shape[1]),
        action_dim=int(actions.shape[1]),
        chunk_size=CHUNK_SIZE,
    ).to(device)
    # Adam refuses an empty parameter list. ObstaclePolicy has no layers until
    # that TODO is filled in, so keep a throwaway weight only in that case.
    if not any(model.parameters()):
        model.register_parameter(
            "_debug_placeholder",
            torch.nn.Parameter(torch.zeros(1, device=device)),
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    sample_states, sample_chunks = next(iter(loader))
    print(f"Dataset: {len(dataset)} samples")
    print(f"  state_dim={states.shape[1]}, action_dim={actions.shape[1]}")
    print(f"  one batch: states {tuple(sample_states.shape)}, action_chunks {tuple(sample_chunks.shape)}")
    print("Stopping inside train_one_epoch. Implement the TODO, then continue.")

    train_loss = train_one_epoch(model, loader, optimizer, device)
    print(f"train_one_epoch loss: {train_loss:.6f}")

    val_loss = evaluate(model, loader, device)
    print(f"evaluate loss: {val_loss:.6f}")


if __name__ == "__main__":
    main()
