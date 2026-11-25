# collect demos in sim
import argparse
from pathlib import Path

import numpy as np

from .env import JS_HZ, PushEnv
from .expert import Expert
from .topics import Recorder


def collect_episode(ep_dir, seed, noise=0.0, cam_drop=0.05, cam_latency=0.04, jitter=0.0005, max_steps=240,
                    hold_steps=6, p_side=0.0):
    env = PushEnv(cam_latency=cam_latency, cam_drop=cam_drop, seed=seed)
    env.reset(seed=seed)
    ex = Expert(noise=noise, p_side=p_side, seed=seed + 10_000)
    rec = Recorder(ep_dir)
    rng = np.random.default_rng(seed + 20_000)
    js_every = int(round(1 / JS_HZ / env.m.opt.timestep))
    tick = [0]

    def on_substep(e):
        tick[0] += 1
        if tick[0] % js_every == 0:
            t = e.t + rng.normal(0, jitter)
            rec.write("joint_states", [t, *e.q(), *e.dq()])
            rec.write("contact", [t, *e.contact()])
            rec.write("object_truth", [e.t, *e.cube_pose()])

    rec.write("joint_states", [env.t, *env.q(), *env.dq()])
    done_at = None
    for k in range(max_steps):
        for stamp, pose in env.camera():
            rec.write("object_pose", [stamp, env.t, *pose])
        q_cmd = ex.act(env)
        rec.write("action", [env.t + rng.normal(0, jitter), *q_cmd, ex.phase_id])
        env.step(q_cmd, on_substep)
        if done_at is None and env.success():
            done_at = k
        if done_at is not None and k - done_at >= hold_steps:
            break
    meta = dict(seed=seed, goal=env.goal.tolist(), success=bool(env.success()), steps=k + 1, expert_noise=noise,
                side=ex.side, p_side=p_side,
                cam_drop=cam_drop, cam_latency=cam_latency, final_cube=env.cube_pose().tolist())
    rec.close(meta)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/clean")
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--cam_drop", type=float, default=0.05)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--p_side", type=float, default=0.0)
    a = ap.parse_args()
    ok = 0
    for i in range(a.episodes):
        m = collect_episode(Path(a.out) / f"ep_{i:06d}", a.seed0 + i, a.noise, a.cam_drop, p_side=a.p_side)
        ok += m["success"]
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{a.episodes} expert success {ok / (i + 1):.2f}", flush=True)
    print(f"collected {a.episodes} -> {a.out}. expert success {ok / a.episodes:.2f}")


if __name__ == "__main__":
    main()
