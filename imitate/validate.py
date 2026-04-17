# demo validation. raw topic health + aligned sequence checks. pass/fail + quality score
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .env import CAM_HZ, CTRL_HZ, JS_HZ, PushEnv

NOMINAL = {"joint_states": 1 / JS_HZ, "object_pose": 1 / CAM_HZ, "action": 1 / CTRL_HZ}
_env = None


def joint_limits():
    global _env
    if _env is None:
        _env = PushEnv()
    return _env.lo, _env.hi


def check_raw(ep_dir):
    issues, info = [], {}
    for topic, dt in NOMINAL.items():
        df = pd.read_csv(Path(ep_dir) / f"{topic}.csv")
        t = df["t"].to_numpy()
        if len(t) < 3:
            issues.append(f"{topic}: too few msgs")
            continue
        d = np.diff(t)
        info[topic] = dict(n=len(t), rate=float(1 / np.median(d)), max_gap=float(d.max()))
        if not np.isfinite(df.to_numpy()).all():
            issues.append(f"{topic}: nan/inf")
        if (d <= 0).mean() > 0.01:
            issues.append(f"{topic}: non monotonic stamps")
        if d.max() > 4 * dt:
            issues.append(f"{topic}: gap {d.max():.3f}s")
        if abs(np.median(d) - dt) > 0.2 * dt:
            issues.append(f"{topic}: rate off ({1 / np.median(d):.1f}hz)")
    return issues, info


def check_aligned(csv, meta, min_valid=0.8, max_jump=0.25, min_len=10):
    df = pd.read_csv(csv)
    issues = []
    q = df[[c for c in df.columns if c.startswith("q_")]].to_numpy()
    a = df[[c for c in df.columns if c.startswith("a_")]].to_numpy()
    lo, hi = joint_limits()
    valid = df["obj_valid"].mean()
    jumps = np.abs(np.diff(a, axis=0)).max() if len(a) > 1 else 0.0
    lim = float(np.maximum(lo - q, q - hi).max())
    if len(df) < min_len:
        issues.append("too short")
    if valid < min_valid:
        issues.append(f"obj valid {valid:.2f}")
    if jumps > max_jump:
        issues.append(f"action jump {jumps:.2f} rad")
    if lim > 0.02:
        issues.append(f"joint limit +{lim:.3f}")
    if not meta.get("success", False):
        issues.append("task failed")
    smooth = float(np.abs(np.diff(a, 2, axis=0)).mean()) if len(a) > 2 else 0.0
    score = float(np.clip(valid, 0, 1) * (1.0 if meta.get("success") else 0.0) * np.exp(-smooth / 0.02)
                  * np.exp(-len(df) / 400))
    return issues, dict(frames=len(df), obj_valid=float(valid), max_jump=float(jumps), smooth=smooth, score=score)


def validate(raw_dir, aligned_dir, min_valid=0.8):
    report = {}
    for ep in sorted(Path(raw_dir).glob("ep_*")):
        meta = json.loads((ep / "meta.json").read_text())
        ri, rinfo = check_raw(ep)
        ai, ainfo = check_aligned(Path(aligned_dir) / f"{ep.name}.csv", meta, min_valid)
        report[ep.name] = dict(passed=not (ri or ai), issues=ri + ai, raw=rinfo, aligned=ainfo)
    n = len(report)
    passed = sum(r["passed"] for r in report.values())
    counts = {}
    for r in report.values():
        for i in r["issues"]:
            k = re.sub(r"[\d.+\-(]+.*", "", i).strip()
            counts[k] = counts.get(k, 0) + 1
    summary = dict(episodes=n, passed=passed, issue_counts=counts)
    (Path(aligned_dir) / "validation.json").write_text(json.dumps(dict(summary=summary, episodes=report), indent=1))
    return summary, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/clean")
    ap.add_argument("--aligned", default="data/aligned/clean")
    a = ap.parse_args()
    s, _ = validate(a.raw, a.aligned)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
