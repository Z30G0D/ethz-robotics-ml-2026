"""Headless entry point so the debugger can stop inside the policy-iteration TODOs.

scripts/run_policy_iteration.py calls PolicyIteration.policy_iteration() and then
opens plots. This driver builds the same Cliff Walking agent and calls
policy_iteration() only, so the session stays on the TODOs in exercises/ex1_mdp.py.

Set a breakpoint on the executable line under each TODO before launching.
A breakpoint on the comment itself will not bind.

    exercises/ex1_mdp.py
        policy_iteration:   raise NotImplementedError("TODO: implement policy iteration main loop")
        policy_evaluation:  raise NotImplementedError("TODO: implement policy evaluation update")
        policy_evaluation:  raise NotImplementedError("TODO: add convergence check")
        policy_improvement: raise NotImplementedError("TODO: compute q-values for policy improvement")

The main loop is the first stop. Evaluation and improvement run only after that
loop calls them. env.P[s][a] is a list of (probability, next_state, reward, done).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from envs.grid_world import CliffWalkingEnv
from exercises.ex1_mdp import PolicyIteration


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
    print("Stopping inside PolicyIteration.policy_iteration. Implement the TODOs, then continue.")

    agent = PolicyIteration(env, theta=1e-3, gamma=0.9)
    value_fn, policy = agent.policy_iteration()
    print(f"value_fn shape={value_fn.shape} policy shape={policy.shape}")


if __name__ == "__main__":
    main()
