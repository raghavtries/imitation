# eval noise study offline vs closed loop and how many rollouts you need
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .dataset import BCDataset, FeatureCfg
from .evaluate import evaluate, load_policy

PHASES = ["approach", "contact", "push"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cmd_rollouts(a):
    seeds = list(range(a.seed0, a.seed0 + a.n))
    out = {}
    for ck in a.ckpts:
        r = evaluate(ck, seeds=seeds, cam_drop=a.cam_drop, cam_latency=a.cam_latency)
        s = np.array(r["per_seed"]["success"], float)
        lo, hi = wilson(s.sum(), len(s))
        out[ck] = dict(success=s.tolist(), progress=r["per_seed"]["progress"])
        print(f"{Path(ck).stem:<24} success {s.mean():.3f}  95% ci [{lo:.3f}, {hi:.3f}]  progress {r['progress']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(seeds=seeds, results=out)))


def wrong_rate(A, B, n, reps, matched, rng):
    true_gap = A.mean() - B.mean()
    if true_gap == 0:
        return None, None
    N = len(A)
    wrong = tie = 0
    for _ in range(reps):
        ia = rng.integers(0, N, n)
        ib = ia if matched else rng.integers(0, N, n)
        gap = A[ia].mean() - B[ib].mean()
        wrong += np.sign(gap) == -np.sign(true_gap)
        tie += gap == 0
    return wrong / reps, tie / reps


def cmd_sampling(a):
    d = json.loads(Path(a.rollouts).read_text())["results"]
    rng = np.random.default_rng(0)
    rows = []
    for (na, ra), (nb, rb) in itertools.combinations(d.items(), 2):
        for metric in ["success", "progress"]:
            A, B = np.array(ra[metric], float), np.array(rb[metric], float)
            for n in a.sizes:
                for matched in [False, True]:
                    w, t = wrong_rate(A, B, n, a.reps, matched, rng)
                    rows.append(dict(a=Path(na).stem, b=Path(nb).stem, metric=metric, n=n,
                                     init="matched" if matched else "random", true_gap=float(A.mean() - B.mean()),
                                     wrong=w, tie=t))
    print(f"{'pair':<46}{'metric':<10}{'n':>4}{'init':>9}{'gap':>8}{'wrong':>8}{'tie':>7}")
    for r in rows:
        if r["wrong"] is None:
            continue
        print(f"{r['a'] + ' vs ' + r['b']:<46}{r['metric']:<10}{r['n']:>4}{r['init']:>9}{r['true_gap']:>8.3f}"
              f"{r['wrong']:>8.3f}{r['tie']:>7.3f}")
    Path(a.out).write_text(json.dumps(rows, indent=1))


def offline_error(policy, data_dir, episodes=None):
    cfg = FeatureCfg(**policy.meta["cfg"])
    ds = BCDataset(data_dir, cfg)
    keep = np.isin(ds.episode, episodes) if episodes is not None else np.ones(len(ds), bool)
    X, Y, ph = ds.x[keep], ds.y[keep], ds.phase[keep]
    P = policy.act_batch(X)
    e = ((P[:, :4] - Y[:, :4]) ** 2).mean(1)
    return dict(all=float(e.mean()), **{PHASES[k]: float(e[ph == k].mean()) if (ph == k).any() else None for k in range(3)})


def cmd_offline(a):
    roll = json.loads(Path(a.rollouts).read_text())["results"]
    rows = []
    for ck in a.ckpts:
        p = load_policy(ck)
        err = offline_error(p, a.data)
        rows.append(dict(ckpt=Path(ck).stem, success=float(np.mean(roll[ck]["success"])),
                         progress=float(np.mean(roll[ck]["progress"])), **{f"err_{k}": v for k, v in err.items()}))
        print(rows[-1])
    out = dict(rows=rows, spearman={})
    if len(rows) >= 3:
        s = [r["success"] for r in rows]
        for k in ["all", *PHASES]:
            v = [r[f"err_{k}"] for r in rows]
            if None not in v:
                rho, pv = spearmanr(v, s)
                out["spearman"][k] = dict(rho=float(rho), p=float(pv))
        print("spearman(offline err, success):", json.dumps(out["spearman"], indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("rollouts")
    r.add_argument("--ckpts", nargs="+", required=True)
    r.add_argument("--n", type=int, default=1000)
    r.add_argument("--seed0", type=int, default=200_000)
    r.add_argument("--cam_drop", type=float, default=0.05)
    r.add_argument("--cam_latency", type=float, default=0.04)
    r.add_argument("--out", default="study/rollouts.json")
    s = sp.add_parser("sampling")
    s.add_argument("--rollouts", default="study/rollouts.json")
    s.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 50])
    s.add_argument("--reps", type=int, default=2000)
    s.add_argument("--out", default="study/sampling.json")
    o = sp.add_parser("offline")
    o.add_argument("--ckpts", nargs="+", required=True)
    o.add_argument("--data", required=True)
    o.add_argument("--rollouts", default="study/rollouts.json")
    o.add_argument("--out", default="study/offline.json")
    a = ap.parse_args()
    {"rollouts": cmd_rollouts, "sampling": cmd_sampling, "offline": cmd_offline}[a.cmd](a)


if __name__ == "__main__":
    main()
