# behavior cloning train
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .dataset import BCDataset, FeatureCfg
from .policy import MLPPolicy


def train(dataset_dir, out, epochs=60, batch=256, lr=1e-3, val_frac=0.1, seed=0, device="cpu", log=True, cfg=None):
    torch.manual_seed(seed)
    cfg = cfg or FeatureCfg()
    ds = BCDataset(dataset_dir, cfg)
    eps = np.unique(ds.episode)
    rng = np.random.default_rng(seed)
    n_val = int(val_frac * len(eps)) if len(eps) > 1 else 0
    val_eps = set(rng.choice(eps, max(1, n_val), replace=False).tolist()) if len(eps) > 1 else set()
    idx_tr = [i for i, e in enumerate(ds.episode) if e not in val_eps]
    idx_val = [i for i, e in enumerate(ds.episode) if e in val_eps] or idx_tr
    xs, ys_ = ds.x[idx_tr], ds.y[idx_tr]
    st = dict(x_mean=xs.mean(0), x_std=xs.std(0) + 1e-6, y_mean=ys_.mean(0), y_std=ys_.std(0) + 1e-6)
    policy = MLPPolicy(ds.x.shape[1], ds.y.shape[1], stats=st).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tr = DataLoader(Subset(ds, idx_tr), batch_size=batch, shuffle=True)
    va = DataLoader(Subset(ds, idx_val), batch_size=1024)
    ym, ys = policy.y_mean, policy.y_std
    hist = []
    for ep in range(epochs):
        policy.train()
        tl = 0
        for x, y in tr:
            loss = ((policy.forward_norm(x.to(device)) - (y.to(device) - ym) / ys) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(x)
        sched.step()
        policy.eval()
        with torch.no_grad():
            vl = sum((((policy.forward_norm(x) - (y - ym) / ys) ** 2).mean().item() * len(x)) for x, y in va)
        hist.append((tl / len(idx_tr), vl / max(len(idx_val), 1)))
        if log and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  epoch {ep:3d} train {hist[-1][0]:.4f} val {hist[-1][1]:.4f}", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    policy.cpu().save(out, dict(dataset=str(dataset_dir), epochs=epochs, history=hist, cfg=cfg.to_dict(), arch="single"))
    return policy, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/lerobot/clean")
    ap.add_argument("--out", default="ckpt/clean.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--estimator", default="kf", choices=["kf", "latest"])
    ap.add_argument("--no_contact", action="store_true")
    a = ap.parse_args()
    train(a.data, a.out, a.epochs, cfg=FeatureCfg(estimator=a.estimator, contact=not a.no_contact))


if __name__ == "__main__":
    main()
