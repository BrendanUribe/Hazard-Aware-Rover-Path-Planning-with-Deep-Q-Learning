"""Greedy evaluation on unseen maps."""
import numpy as np

from rover.env import RoverEnv

def evaluate(agent, n_maps=5, episodes_per_map=20, seed=10_000, **env_kwargs):
    outcomes, steps, returns = [], [], []

    for m in range(n_maps):
        source_env = RoverEnv(**env_kwargs)
        source_env.reset(seed=seed + m)
        fixed_grid = source_env.grid.copy()
        fixed_start = source_env.start
        fixed_goal = source_env.goal
        env = RoverEnv(fixed_map=fixed_grid,fixed_start=fixed_start,fixed_goal=fixed_goal,**env_kwargs)

        for e in range(episodes_per_map):
            obs, _ =env.reset(seed=seed + 1000 * m + e)
            done = False
            ret = 0.0
            t = 0

            while not done:
                action = agent.act(obs, eps=0.0, action_mask=env.valid_actions())
                obs, reward, terminated, truncated, info = env.step(action)
                ret += reward
                t += 1
                done = terminated or truncated

            outcomes.append(info["outcome"])
            steps.append(t)
            returns.append(ret)

    n = len(outcomes)

    return {"success": outcomes.count("success") / n,"crater": outcomes.count("crater") / n,"battery": outcomes.count("battery") / n,
        "timeout": outcomes.count("timeout") / n,"mean_steps": float(np.mean(steps)),"mean_return": float(np.mean(returns))}




# def evaluate(agent, n_maps: int = 5, episodes_per_map: int = 20, seed: int = 10_000, **env_kwargs) -> dict:
#     outcomes, steps, returns = [], [], []
#     for m in range(n_maps):
#         env = RoverEnv(**env_kwargs)
#         obs, _ = env.reset(seed=seed + m)
#         fixed = env.grid.copy()
#         env = RoverEnv(fixed_map=fixed, **env_kwargs)  # same map, stochastic slip across episodes
#         for e in range(episodes_per_map):
#             obs, _ = env.reset(seed=seed + 1000 * m + e)
#             done, ret, t = False, 0.0, 0
#             while not done:
#                 obs, r, term, trunc, info = env.step(agent.act(obs, eps=0.0))
#                 ret, t, done = ret + r, t + 1, term or trunc
#             outcomes.append(info["outcome"]); steps.append(t); returns.append(ret)
#     n = len(outcomes)
#     return {"success": outcomes.count("success") / n, "crater": outcomes.count("crater") / n,
#             "battery": outcomes.count("battery") / n, "timeout": outcomes.count("timeout") / n,
#             "mean_steps": float(np.mean(steps)), "mean_return": float(np.mean(returns))}


