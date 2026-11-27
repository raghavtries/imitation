# batched policy rollouts in sim with online kalman and contact features
import argparse
from collections import deque

import numpy as np
import torch

from .dataset import FeatureCfg, OnlineFeatures
from .env import PushEnv
from .estimator import ObjectKF
from .policy import load_any


def load_policy(path):
    return load_any(path)


class Run:
    def __init__(self, seed, cfg, cam_drop, cam_latency, max_age):
        self.env = PushEnv(cam_drop=cam_drop, cam_latency=cam_latency, seed=seed)
        self.env.reset(seed=seed)
        self.seed, self.max_age = seed, max_age
        self.start = self.env.cube_pose()[:2].copy()
        self.feats, self.kf = OnlineFeatures(cfg), ObjectKF()
        self.touch = deque(maxlen=8)
        self.last, self.stamp = np.zeros(3), None
        self.queue, self.done, self.result = [], False, None

    def observe(self):
        e = self.env
        force, touching = e.contact()
        self.touch.append(touching > 0.5)
        recent = any(self.touch)
        for s, pose in e.camera():
            self.last, self.stamp = pose, s
            self.kf.update(s, pose, recent)
        est = self.kf.estimate(e.t, recent)[0]
        age = e.t - self.stamp if self.stamp is not None else 1e3
        valid = float(self.stamp is not None and age <= self.max_age)
        envv = np.array([*self.last, min(age, 1e3), valid, *est, force, touching, *e.goal])
        return self.feats.push(np.concatenate([e.q(), e.dq()]), envv)


def rollouts(policy, seeds, cfg, exec_steps=1, cam_drop=0.05, cam_latency=0.04, max_steps=240, max_age=0.25):
    torch.manual_seed(int(seeds[0]) if len(seeds) else 0)
    runs = [Run(s, cfg, cam_drop, cam_latency, max_age) for s in seeds]
    for k in range(max_steps):
        live = [r for r in runs if not r.done]
        if not live:
            break
        obs = [r.observe() for r in live]
        need = [i for i, r in enumerate(live) if not r.queue]
        if need:
            chunks = policy.act_batch(np.stack([obs[i] for i in need]).astype(np.float32))
            for i, c in zip(need, chunks):
                r = live[i]
                r.queue = [r.env.q() + d for d in c.reshape(-1, 4)[:exec_steps]]
        for r in live:
            r.env.step(r.queue.pop(0))
            if r.env.success():
                r.done, r.result = True, dict(seed=r.seed, success=True, steps=k + 1, progress=1.0)
    for r in runs:
        if not r.done:
            r.result = dict(seed=r.seed, success=False, steps=max_steps, progress=r.env.progress(r.start))
    return [r.result for r in runs]


def evaluate(ckpt, episodes=50, seed0=100_000, seeds=None, batch=64, **kw):
    policy = load_policy(ckpt) if isinstance(ckpt, str) else ckpt
    cfg = FeatureCfg(**policy.meta.get("cfg", {}))
    exec_steps = policy.meta.get("exec_steps", 1)
    seeds = list(seeds) if seeds is not None else [seed0 + i for i in range(episodes)]
    res = []
    for i in range(0, len(seeds), batch):
        res += rollouts(policy, seeds[i:i + batch], cfg, exec_steps, **kw)
    ok = np.array([r["success"] for r in res])
    prog = np.array([r["progress"] for r in res])
    steps = np.array([r["steps"] for r in res])
    return dict(success=float(ok.mean()), progress=float(prog.mean()), n=len(seeds),
                steps_on_success=float(steps[ok].mean()) if ok.any() else None,
                per_seed=dict(seeds=seeds, success=ok.tolist(), progress=prog.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/base.pt")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--cam_drop", type=float, default=0.05)
    ap.add_argument("--cam_latency", type=float, default=0.04)
    a = ap.parse_args()
    r = evaluate(a.ckpt, a.episodes, cam_drop=a.cam_drop, cam_latency=a.cam_latency)
    r.pop("per_seed")
    print(r)


if __name__ == "__main__":
    main()
