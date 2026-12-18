"""Headless entry point so the debugger can stop inside the value-iteration TODOs.

scripts/run_value_iteration.py calls ValueIteration.value_iteration() and then
opens plots. This driver builds the same Cliff Walking agent and calls
value_iteration() only, so the session stays on the TODOs in exercises/ex1_mdp.py.

Set a breakpoint on the executable line under each TODO before launching.
A breakpoint on the comment itself will not bind.

    exercises/ex1_mdp.py
        value_iteration:  raise NotImplementedError("TODO: implement value iteration update")
        value_iteration:  raise NotImplementedError("TODO: add convergence check")
        get_policy:       raise NotImplementedError("TODO: compute q-values for greedy policy extraction")

env.P[s][a] is a list of (probability, next_state, reward, done).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from envs.grid_world import CliffWalkingEnv
from exercises.ex1_mdp import ValueIteration


def main() -> None:
    env = CliffWalkingEnv(slip_chance=0.0)
    start = env.start_state
    action = 0
    print(
        f"n_states={env.n_states} n_actions={env.n_actions} "
        f"start_state={start}"
    )
    print(f"P[{start}][{action}] = {env.P[start][action]}")
    print("Each entry is (probability, next_state, reward, done).")
    print("Stopping inside ValueIteration.value_iteration. Implement the TODOs, then continue.")

    agent = ValueIteration(env, theta=1e-3, gamma=0.9)
    value_fn, policy = agent.value_iteration()
    print(f"value_fn shape={value_fn.shape} policy shape={policy.shape}")


if __name__ == "__main__":
    main()
