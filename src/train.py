"""Train a masked actor-critic (A2C with GAE) on the partitioning environment and evaluate it.

Data splits:
  train      200 synthetic graphs (60-120 nodes)        -> gradient updates
  validation 10 synthetic graphs (same distribution)    -> choose best checkpoint
  test       synthetic 100/200/300 nodes + 3 small real graphs + SNAP email-Eu-core
                                                        -> reported results only

Variants:
  gnn        proposed: GraphSAGE encoder + partial-assignment context
  mlp        RL baseline without a GNN (node features only, no neighbour aggregation)
  gnn_noctx  ablation: GNN but the partial assignment and loads are hidden from the agent
  gat        alternative encoder (graph attention)
  gnn_ppo    alternative RL algorithm (PPO)

Contribution study (why does GNN+RL lose to greedy?):
  gnn_nbr           + per-partition neighbour fractions in the state (representation)
  gnn_bc            + warm start by imitating the greedy heuristic, then RL (optimisation)
  gnn_nbr_bc        both
  gnn_order_degree  nodes placed in degree order instead of BFS
  gnn_order_random  nodes placed in a random order (new order each training episode)

Settings are read from config.json (via --config) and can be overridden on the command line.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from env import PartitionEnv, evaluate_partition
from graphs import build_test_sets, build_train_pool, build_val_set
from model import Policy

VARIANTS = {
    "gnn": dict(use_gnn=True, context=True),
    "mlp": dict(use_gnn=False, context=True),
    "gnn_noctx": dict(use_gnn=True, context=False),
    "gat": dict(use_gnn="gat", context=True),
    "gnn_ppo": dict(use_gnn=True, context=True, algo="ppo"),
    # Contribution study
    "gnn_nbr": dict(use_gnn=True, context=True, nbr_counts=True),
    "gnn_bc": dict(use_gnn=True, context=True, bc=True),
    "gnn_nbr_bc": dict(use_gnn=True, context=True, nbr_counts=True, bc=True),
    "gnn_order_degree": dict(use_gnn=True, context=True, order="degree"),
    "gnn_order_random": dict(use_gnn=True, context=True, order="random"),
}


def make_env(G, args, cfg, rng=None):
    """Build the environment for a variant. Random order: a new order per training episode
    (rng given), and a fixed order (seed 0) for validation and test."""
    order = cfg.get("order", "bfs")
    order_seed = int(rng.integers(2**31 - 1)) if (rng is not None and order == "random") else 0
    return PartitionEnv(G, args.k, args.eps, args.w_cut, args.w_bal, cfg["context"],
                        nbr_counts=cfg.get("nbr_counts", False), order=order, order_seed=order_seed)


def bc_pretrain(policy, pool, rng, args, cfg):
    """Imitation warm start: train the actor to copy the greedy heuristic's choices
    (cross-entropy on masked logits), following the teacher's actions. Returns final accuracy."""
    opt = torch.optim.Adam(policy.parameters(), lr=args.bc_lr)
    acc = float("nan")
    for it in range(args.bc_iters):
        losses, hits = [], []
        for _ in range(args.batch):
            env = make_env(pool[int(rng.integers(len(pool)))], args, cfg, rng)
            env.reset()
            X_ep, c_ep, m_ep, a_ep = [], [], [], []
            while not env.done:
                a = env.greedy_action()
                X_ep.append(env.obs()); c_ep.append(env.t); m_ep.append(env.mask()); a_ep.append(a)
                env.step(a)
            logits, _ = policy(torch.from_numpy(np.stack(X_ep)), mean_adj(env), torch.tensor(c_ep))
            logits = logits.masked_fill(~torch.from_numpy(np.stack(m_ep)), -1e9)
            target = torch.tensor(a_ep)
            losses.append(F.cross_entropy(logits, target, reduction="none"))
            hits.append((logits.argmax(-1) == target).float())
        loss = torch.cat(losses).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()
        acc = float(torch.cat(hits).mean())
        if it % 20 == 0 or it == args.bc_iters - 1:
            print(f"[{args.variant} s{args.seed}] imitation it {it:4d} loss {float(loss):.4f} "
                  f"acc {acc:.3f}", flush=True)
    return acc


def mean_adj(env):
    A = torch.from_numpy(env.A)
    deg = A.sum(1, keepdim=True).clamp(min=1.0)
    return A / deg


def run_episode(env, policy, A_mean, greedy=False):
    env.reset()
    steps, values = [], []
    while not env.done:
        X = env.obs()
        mask = env.mask()
        with torch.no_grad():
            logits, value = policy(torch.from_numpy(X)[None], A_mean, torch.tensor([env.t]))
        logits = logits[0].masked_fill(torch.from_numpy(~mask), -1e9)
        a = int(logits.argmax()) if greedy else int(Categorical(logits=logits).sample())
        r, _ = env.step(a)
        steps.append((X, env.t - 1, mask, a, r))
        values.append(float(value[0]))
    return steps, values


def episode_terms(policy, A_mean, steps, values, gamma=1.0, lam=0.95):
    """Recompute log-probs, values and entropy with gradients, and build GAE targets."""
    Xs = torch.from_numpy(np.stack([s[0] for s in steps]))
    cur = torch.tensor([s[1] for s in steps])
    masks = torch.from_numpy(np.stack([s[2] for s in steps]))
    acts = torch.tensor([s[3] for s in steps])
    rews = np.array([s[4] for s in steps], dtype=np.float32)

    logits, v = policy(Xs, A_mean, cur)
    logits = logits.masked_fill(~masks, -1e9)
    logp_all = F.log_softmax(logits, -1)
    logp = logp_all.gather(1, acts[:, None]).squeeze(1)
    entropy = -(logp_all.exp() * logp_all).sum(-1)

    T = len(rews)
    vals = np.array(values + [0.0], dtype=np.float32)
    adv = np.zeros(T, dtype=np.float32)
    last = 0.0
    for t in reversed(range(T)):
        delta = rews[t] + gamma * vals[t + 1] - vals[t]
        last = delta + gamma * lam * last
        adv[t] = last
    returns = torch.from_numpy(adv + vals[:-1])
    return logp, v, entropy, torch.from_numpy(adv), returns


def greedy_rows(graphs, policy, args, cfg):
    rows = []
    for G in graphs:
        env = make_env(G, args, cfg)
        run_episode(env, policy, mean_adj(env), greedy=True)
        rows.append(evaluate_partition(G, env.assignment(), args.k, args.eps))
    return rows


def ppo_update(policy, opt, pool, rng, args, cfg):
    """One PPO update (Schulman et al., 2017): collect a batch of episodes with the current
    policy, then take several passes over it with the clipped surrogate objective.
    Returns (training cut ratios of the batch, mean entropy of the last pass)."""
    batch, cuts = [], []
    for _ in range(args.batch):
        G = pool[int(rng.integers(len(pool)))]
        env = make_env(G, args, cfg, rng)
        A_mean = mean_adj(env)
        steps, values = run_episode(env, policy, A_mean)
        with torch.no_grad():
            old_lp, _, _, adv, ret = episode_terms(policy, A_mean, steps, values)
        batch.append((A_mean, steps, values, old_lp, adv, ret))
        cuts.append(env.cut / max(env.m, 1))

    adv_all = torch.cat([b[4] for b in batch])
    mu, sd = adv_all.mean(), adv_all.std() + 1e-8

    ent = torch.tensor(0.0)
    for _ in range(args.ppo_epochs):
        losses, ents = [], []
        for A_mean, steps, values, old_lp, adv, ret in batch:
            lp, v, en, _, _ = episode_terms(policy, A_mean, steps, values)
            a = (adv - mu) / sd
            ratio = torch.exp(lp - old_lp)
            surr = torch.min(ratio * a, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * a)
            vf = 0.5 * (ret - v) ** 2
            losses.append(-surr + args.vf_coef * vf - args.ent_coef * en)
            ents.append(en)
        loss = torch.cat(losses).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()
        ent = torch.cat(ents).mean()
    return cuts, ent


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = VARIANTS[args.variant]
    pool = build_train_pool(args.k, args.train_graphs, seed=1000 + args.seed)
    val_graphs = build_val_set(args.k, args.val_graphs)

    probe = make_env(pool[0], args, cfg)
    policy = Policy(probe.feat_dim, args.k, args.hidden, use_gnn=cfg["use_gnn"])

    log, best = [], {"score": float("inf"), "iter": -1, "state": None}
    t0 = time.time()
    bc_info = None
    if cfg.get("bc"):
        acc = bc_pretrain(policy, pool, rng, args, cfg)
        rows = greedy_rows(val_graphs, policy, args, cfg)
        score = float(np.mean([r["cut_ratio"] + args.w_bal * r["imbalance"] for r in rows]))
        # The imitation-only policy competes for the best checkpoint too (best_iter = -1).
        best = {"score": score, "iter": -1, "state": copy.deepcopy(policy.state_dict())}
        bc_test = {g: greedy_rows(gs, policy, args, cfg) for g, gs in build_test_sets(args.k).items()}
        bc_info = {"train_accuracy": acc, "val_objective": score, "test": bc_test,
                   "time_s": time.time() - t0}
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    for it in range(args.iters):
        if cfg.get("algo", "a2c") == "ppo":
            cuts, ent = ppo_update(policy, opt, pool, rng, args, cfg)
        else:
            logps, vals_, ents, advs, rets, cuts = [], [], [], [], [], []
            for _ in range(args.batch):
                G = pool[int(rng.integers(len(pool)))]
                env = make_env(G, args, cfg, rng)
                A_mean = mean_adj(env)
                steps, values = run_episode(env, policy, A_mean)
                lp, v, en, adv, ret = episode_terms(policy, A_mean, steps, values)
                logps.append(lp); vals_.append(v); ents.append(en); advs.append(adv); rets.append(ret)
                cuts.append(env.cut / max(env.m, 1))

            adv_all = torch.cat(advs)
            adv_all = (adv_all - adv_all.mean()) / (adv_all.std() + 1e-8)
            pg = -(torch.cat(logps) * adv_all).mean()
            vf = 0.5 * ((torch.cat(rets) - torch.cat(vals_)) ** 2).mean()
            ent = torch.cat(ents).mean()
            loss = pg + args.vf_coef * vf - args.ent_coef * ent

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            opt.step()

        ent_val = float(ent.detach())
        entry = {"iter": it, "train_cut_ratio": float(np.mean(cuts)), "entropy": ent_val}

        # Validation: same objective the agent is trained on (cut ratio + w_bal * imbalance).
        if (it + 1) % args.val_every == 0 or it == args.iters - 1:
            rows = greedy_rows(val_graphs, policy, args, cfg)
            score = float(np.mean([r["cut_ratio"] + args.w_bal * r["imbalance"] for r in rows]))
            entry["val_objective"] = score
            if score < best["score"]:
                best = {"score": score, "iter": it, "state": copy.deepcopy(policy.state_dict())}
        log.append(entry)

        if it % 20 == 0 or it == args.iters - 1:
            print(f"[{args.variant} s{args.seed}] it {it:4d} train_cut {np.mean(cuts):.4f} "
                  f"ent {ent_val:.3f} val {entry.get('val_objective', float('nan')):.4f} "
                  f"t={time.time() - t0:.0f}s", flush=True)

    policy.load_state_dict(best["state"])  # best checkpoint by validation objective
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.variant}{args.tag}_seed{args.seed}"
    torch.save(policy.state_dict(), os.path.join(args.out, f"{name}.pt"))

    test = {}
    for group, graphs in build_test_sets(args.k).items():
        test[group] = greedy_rows(graphs, policy, args, cfg)

    out = {"variant": args.variant, "seed": args.seed, "args": vars(args),
           "best_iter": best["iter"], "best_val_objective": best["score"],
           "train_time_s": time.time() - t0, "log": log, "test": test,
           "imitation_only": bc_info}
    with open(os.path.join(args.out, f"{name}.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


DEFAULTS = {
    "variant": "gnn", "k": 4, "eps": 0.05, "w_cut": 1.0, "w_bal": 0.5, "seed": 0,
    "iters": 400, "batch": 8, "train_graphs": 200, "val_graphs": 10, "val_every": 25,
    "hidden": 64, "lr": 3e-4, "vf_coef": 0.5, "ent_coef": 0.01, "out": "results",
    "ppo_epochs": 4, "clip": 0.2, "bc_iters": 100, "bc_lr": 1e-3,
}


def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args(argv)

    p = argparse.ArgumentParser(parents=[pre])
    defaults = dict(DEFAULTS)
    if known.config:
        with open(known.config) as f:
            defaults.update(json.load(f))
    p.set_defaults(**defaults)
    p.add_argument("--variant", choices=list(VARIANTS))
    p.add_argument("--k", type=int)
    p.add_argument("--eps", type=float)
    p.add_argument("--w_cut", type=float)
    p.add_argument("--w_bal", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--iters", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--train_graphs", type=int)
    p.add_argument("--val_graphs", type=int)
    p.add_argument("--val_every", type=int)
    p.add_argument("--hidden", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--vf_coef", type=float)
    p.add_argument("--ent_coef", type=float)
    p.add_argument("--out")
    p.add_argument("--tag", default="", help="suffix added to output file names")
    p.add_argument("--ppo_epochs", type=int, help="PPO only: passes over each batch")
    p.add_argument("--clip", type=float, help="PPO only: clipping range")
    p.add_argument("--bc_iters", type=int, help="imitation warm start: updates (gnn_bc variants)")
    p.add_argument("--bc_lr", type=float, help="imitation warm start: learning rate")
    return p.parse_args(argv)


if __name__ == "__main__":
    torch.set_num_threads(1)
    train(parse_args())
