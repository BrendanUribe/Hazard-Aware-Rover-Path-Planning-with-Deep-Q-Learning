"""Train PPO on randomly generated maps. Usage: python scripts/train_ppo.py --iterations 500 --seed 0

One iteration = collect n_envs * n_steps transitions, compute GAE, run n_epochs of minibatch updates.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from rover.env import RoverEnv
from rover.evaluate import evaluate
from rover.ppo import PPOAgent, PPOConfig, compute_gae


def sample_map_kwargs(rng, size, b0, b_max):
    """Generate varied terrain settings for PPO training."""
    while True:
        p_gravel = rng.uniform(0.05, 0.35)
        p_boulder = rng.uniform(0.03, 0.20)
        p_crater = rng.uniform(0.02, 0.15)

        if p_gravel + p_boulder + p_crater <= 0.70:
            return {"n": size,"b0": b0,"b_max": b_max,"p_gravel": float(p_gravel),"p_boulder": float(p_boulder),"p_crater": float(p_crater)}



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--p-slip", type=float, default=0.30)
    p.add_argument("--b0", type=int, default=15)
    p.add_argument("--size", type=int, default=10)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--n-steps", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--ent-decay", action="store_true", help="linearly decay the entropy bonus to 0 over training")
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--target-kl", type=float, default=0.02, help="<=0 disables KL early stopping")
    p.add_argument("--reward-scale", type=float, default=0.05,
                   help="multiply rewards by this for learning only (keeps relative penalties; logs/eval stay in env units)")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--eval-maps", type=int, default=5, help="unseen maps per evaluation (x20 episodes each)")
    p.add_argument("--eval-every", type=int, default=25, help="iterations between evaluations")
    p.add_argument("--out", default="runs")
    p.add_argument("--unlimited-battery",action="store_true",help="disable practical battery depletion during diagnostic training") 
    a = p.parse_args()
    
    battery = 300 if a.unlimited_battery else a.b0

    def training_map_kwargs(rng):
        return sample_map_kwargs(rng,size=a.size,b0=a.b0,b_max=battery)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    env_kw = dict(p_slip=a.p_slip, b0=battery, b_max = battery, size=a.size)
    cfg = PPOConfig(n_envs=a.n_envs, n_steps=a.n_steps, batch_size=a.batch_size, n_epochs=a.epochs, lr=a.lr,
                    clip_eps=a.clip, gamma=a.gamma, gae_lambda=a.gae_lambda, ent_coef=a.ent_coef,
                    hidden=a.hidden, target_kl=a.target_kl if a.target_kl > 0 else None)
    # envs = [RoverEnv(**env_kw) for _ in range(cfg.n_envs)]
    # envs = [RoverEnv(**env_kw,map_kwargs=lambda rng: sample_map_kwargs(rng,size=env_kw["size"],b0=env_kw["b0"])) for _ in range(cfg.n_envs)]
    train_env_kw = dict(env_kw)
    train_env_kw["map_kwargs"] = training_map_kwargs
    envs = [RoverEnv(**train_env_kw)for _ in range(cfg.n_envs)]

    agent = PPOAgent(envs[0].obs_dim, cfg)
    out = Path(a.out) / f"ppo_seed{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))

    H, E = cfg.n_steps, cfg.n_envs
    obs = np.stack([e.reset(seed=a.seed * 1000 + i)[0] for i, e in enumerate(envs)])
    ep_ret, ep_returns, log, steps_done = np.zeros(E), [], [], 0

    best_success = -1.0

    for it in range(1, a.iterations + 1):
        if a.ent_decay:
            agent.cfg.ent_coef = a.ent_coef * (1 - (it - 1) / a.iterations)
        B_obs = np.zeros((H, E) + obs.shape[1:], np.float32)
        B_act = np.zeros((H, E), np.int64)
        B_logp, B_val, B_rew, B_done = (np.zeros((H, E), np.float32) for _ in range(4))
        B_mask = np.zeros((H, E, 4), dtype=bool)

        for t in range(H):  # --- 1. collect rollout with pi_old
            action_masks = np.stack([env.valid_actions() for env in envs])
            B_mask[t] = action_masks
            act, logp, val = agent.sample(obs,action_masks=action_masks) 
            B_obs[t], B_act[t], B_logp[t], B_val[t] = obs, act, logp, val

            for i, e in enumerate(envs):
                o2, r, term, trunc, _ = e.step(int(act[i]))
                ep_ret[i] += r
                r_learn = r * a.reward_scale
                if trunc:  # time limit: bootstrap from the final observation, then cut the trace
                    r_learn += cfg.gamma * float(agent.values(o2[None])[0])
                B_rew[t, i], B_done[t, i] = r_learn, float(term or trunc)
                if term or trunc:
                    ep_returns.append(ep_ret[i]); ep_ret[i] = 0.0
                    o2, _ = e.reset()  # next episode starts on a fresh random map
                obs[i] = o2
            steps_done += E

        # --- 2. advantages (raw) and critic targets R = A + V_old
        adv = compute_gae(B_rew, B_val, agent.values(obs), B_done, cfg.gamma, cfg.gae_lambda)
        ret = adv + B_val

        # --- 3-4. minibatch optimisation against the fixed rollout reference
        stats = agent.update(B_obs.reshape(H * E, -1), B_act.reshape(-1), B_logp.reshape(-1),
                             adv.reshape(-1), ret.reshape(-1), action_masks=B_mask.reshape(H * E, 4))

        if it % a.eval_every == 0 or it == a.iterations:
            # m = evaluate(agent, n_maps=a.eval_maps, **env_kw)
            m = evaluate(agent, n_maps=a.eval_maps, **train_env_kw)
            m.update(iteration=it, steps=steps_done, train_return=float(np.mean(ep_returns[-100:])) if ep_returns else 0.0,
                     **{k: round(v, 5) for k, v in stats.items()})
            log.append(m)
            if m["success"] > best_success:
                best_success = m["success"]
                torch.save(agent.ac.state_dict(), out / "best_model.pt")
                print(f"Saved best model with success={best_success:.3f}")
            print(json.dumps(m))
            (out / "log.json").write_text(json.dumps(log, indent=1))
            torch.save(agent.ac.state_dict(), out / "model.pt")


if __name__ == "__main__":
    main()
