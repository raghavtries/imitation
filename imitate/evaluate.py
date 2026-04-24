# closed loop policy rollouts in sim. same feature path as training (causal camera, age, hold)
import argparse

import numpy as np

from .dataset import features
from .env import PushEnv
from .policy import MLPPolicy


def rollout(policy, seed, cam_drop=0.05, cam_latency=0.04, max_steps=240, max_age=0.25, obs_delay=0.0):
    env = PushEnv(cam_drop=cam_drop, cam_latency=cam_latency + obs_delay, seed=seed)
    env.reset(seed=seed)
    last, stamp = np.zeros(3), None
    for k in range(max_steps):
        for s, pose in env.camera():
            last, stamp = pose, s
        age = env.t - stamp if stamp is not None else 1e3
        valid = float(stamp is not None and age <= max_age)
        state = np.concatenate([env.q(), env.dq()])
        envs = np.array([*last, min(age, 1e3), valid, *env.goal])
        q_cmd = env.q() + policy.act(features(state, envs))
        env.step(q_cmd)
        if env.success():
            return True, k + 1
    return False, max_steps


def evaluate(ckpt, episodes=50, seed0=100_000, **kw):
    policy = MLPPolicy.load(ckpt) if isinstance(ckpt, str) else ckpt
    res = [rollout(policy, seed0 + i, **kw) for i in range(episodes)]
    ok = np.array([r[0] for r in res])
    steps = np.array([r[1] for r in res])
    return dict(success=float(ok.mean()), steps_on_success=float(steps[ok].mean()) if ok.any() else None, n=episodes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/clean.pt")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--cam_drop", type=float, default=0.05)
    a = ap.parse_args()
    print(evaluate(a.ckpt, a.episodes, cam_drop=a.cam_drop))


if __name__ == "__main__":
    main()
