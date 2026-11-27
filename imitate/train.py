# train single step mlp chunk mlp or diffusion policy
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import BCDataset, FeatureCfg
from .diffusion import DiffusionPolicy
from .policy import MLPPolicy

ARCHS = {"single": dict(history=1, horizon=1, exec_steps=1), "chunk": dict(history=4, horizon=16, exec_steps=4),
         "diffusion": dict(history=4, horizon=16, exec_steps=4)}


def split(ds, val_frac, seed):
    eps = np.unique(ds.episode)
    rng = np.random.default_rng(seed)
    n_val = int(val_frac * len(eps)) if len(eps) > 1 else 0
    val_eps = set(rng.choice(eps, max(1, n_val), replace=False).tolist()) if len(eps) > 1 else set()
    tr = [i for i, e in enumerate(ds.episode) if e not in val_eps]
    va = [i for i, e in enumerate(ds.episode) if e in val_eps] or tr
    return tr, va


def train(dataset_dir, out, epochs=60, batch=256, lr=1e-3, val_frac=0.1, seed=0, device="cpu", log=True, cfg=None,
          arch="single", ema=0.995):
    torch.manual_seed(seed)
    a = ARCHS[arch]
    cfg = cfg or FeatureCfg()
    cfg.history, cfg.horizon = a["history"], a["horizon"]
    ds = BCDataset(dataset_dir, cfg)
    idx_tr, idx_val = split(ds, val_frac, seed)
    xs, ys = ds.x[idx_tr], ds.y[idx_tr]
    st = dict(x_mean=xs.mean(0), x_std=xs.std(0) + 1e-6, y_mean=ys.mean(0), y_std=ys.std(0) + 1e-6)
    if arch == "diffusion":
        policy = DiffusionPolicy(ds.x.shape[1], cfg.horizon, stats=st).to(device)
        lr = min(lr, 3e-4)
        loss_fn = lambda p, x, y: p.loss(x, y)
    else:
        policy = MLPPolicy(ds.x.shape[1], ds.y.shape[1], stats=st).to(device)
        loss_fn = lambda p, x, y: ((p.forward_norm(x) - (y - p.y_mean) / p.y_std) ** 2).mean()
    avg = copy.deepcopy(policy)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tr = DataLoader(Subset(ds, idx_tr), batch_size=batch, shuffle=True)
    va = DataLoader(Subset(ds, idx_val), batch_size=1024)
    hist = []
    for ep in range(epochs):
        policy.train()
        tl = 0
        for x, y in tr:
            loss = loss_fn(policy, x.to(device), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pa, pp in zip(avg.parameters(), policy.parameters()):
                    pa.mul_(ema).add_(pp, alpha=1 - ema)
            tl += loss.item() * len(x)
        sched.step()
        avg.eval()
        with torch.no_grad():
            vl = sum(loss_fn(avg, x.to(device), y.to(device)).item() * len(x) for x, y in va)
        hist.append((tl / len(idx_tr), vl / max(len(idx_val), 1)))
        if log and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  epoch {ep:3d} train {hist[-1][0]:.4f} val {hist[-1][1]:.4f}", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    meta = dict(dataset=str(dataset_dir), epochs=epochs, history=hist, cfg=cfg.to_dict(), arch=arch,
                exec_steps=a["exec_steps"], val_episodes=sorted({int(ds.episode[i]) for i in idx_val}))
    avg.cpu().save(out, meta)
    avg.meta = meta
    return avg, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/lerobot/base")
    ap.add_argument("--out", default="ckpt/base.pt")
    ap.add_argument("--arch", default="single", choices=list(ARCHS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--estimator", default="kf", choices=["kf", "latest"])
    ap.add_argument("--no_contact", action="store_true")
    a = ap.parse_args()
    train(a.data, a.out, a.epochs, cfg=FeatureCfg(estimator=a.estimator, contact=not a.no_contact), arch=a.arch)


if __name__ == "__main__":
    main()
