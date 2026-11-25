# policy rollouts in sim with online kalman and contact features
import argparse
from collections import deque

import numpy as np

from .dataset import FeatureCfg, OnlineFeatures
from .env import PushEnv
from .estimator import ObjectKF
from .policy import MLPPolicy


def load_policy(path):
    return MLPPolicy.load(path)


def rollout(policy, seed, cfg, cam_drop=0.05, cam_latency=0.04, max_steps=240, max_age=0.25, exec_steps=1):
    env = PushEnv(cam_drop=cam_drop, cam_latency=cam_latency, seed=seed)
    env.reset(seed=seed)
    start = env.cube_pose()[:2].copy()
    feats, kf = OnlineFeatures(cfg), ObjectKF()
    touch_hist = deque(maxlen=8)
    last, stamp = np.zeros(3), None
    queue = []
    for k in range(max_steps):
        force, touching = env.contact()
        touch_hist.append(touching > 0.5)
        recent = any(touch_hist)
        for s, pose in env.camera():
            last, stamp = pose, s
            kf.update(s, pose, recent)
        est = kf.estimate(env.t, recent)[0]
        age = env.t - stamp if stamp is not None else 1e3
        valid = float(stamp is not None and age <= max_age)
        state = np.concatenate([env.q(), env.dq()])
        envv = np.array([*last, min(age, 1e3), valid, *est, force, touching, *env.goal])
        x = feats.push(state, envv)
        if not queue:
            chunk = policy.act(x).reshape(-1, 4)
            queue = [env.q() + d for d in chunk[:exec_steps]]
        env.step(queue.pop(0))
        if env.success():
            return dict(success=True, steps=k + 1, progress=1.0)
    return dict(success=False, steps=max_steps, progress=env.progress(start))


def evaluate(ckpt, episodes=50, seed0=100_000, seeds=None, **kw):
    policy = load_policy(ckpt) if isinstance(ckpt, str) else ckpt
    cfg = FeatureCfg(**policy.meta.get("cfg", {}))
    exec_steps = policy.meta.get("exec_steps", 1)
    seeds = list(seeds) if seeds is not None else [seed0 + i for i in range(episodes)]
    res = [rollout(policy, s, cfg, exec_steps=exec_steps, **kw) for s in seeds]
    ok = np.array([r["success"] for r in res])
    prog = np.array([r["progress"] for r in res])
    steps = np.array([r["steps"] for r in res])
    return dict(success=float(ok.mean()), progress=float(prog.mean()), n=len(seeds),
                steps_on_success=float(steps[ok].mean()) if ok.any() else None,
                per_seed=dict(seeds=seeds, success=ok.tolist(), progress=prog.tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/clean.pt")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--cam_drop", type=float, default=0.05)
    ap.add_argument("--cam_latency", type=float, default=0.04)
    a = ap.parse_args()
    r = evaluate(a.ckpt, a.episodes, cam_drop=a.cam_drop, cam_latency=a.cam_latency)
    r.pop("per_seed")
    print(r)


if __name__ == "__main__":
    main()
