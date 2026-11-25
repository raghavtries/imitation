import json
import subprocess
from pathlib import Path

import pandas as pd

from .estimator import track

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "stream_sync"


def sync_episode(ep_dir, out_csv, act_offset=0.0, obj_offset=0.0, obj_drop=0.0, max_age=0.25, seed=0, stamp="recv"):
    args = [str(BIN), str(ep_dir), str(out_csv), "--act_offset", str(act_offset), "--obj_offset", str(obj_offset),
            "--obj_drop", str(obj_drop), "--max_age", str(max_age), "--seed", str(seed), "--stamp", stamp]
    r = subprocess.run(args, capture_output=True, text=True, check=True)
    add_estimates(out_csv)
    return json.loads(r.stdout)


def add_estimates(out_csv, **kw):
    df = pd.read_csv(out_csv)
    msgs = pd.read_csv(f"{out_csv}.obj.csv").sort_values("recv").to_dict("records")
    contact = df["contact_in_contact"].to_numpy() > 0.5 if "contact_in_contact" in df else [False] * len(df)
    est = track(msgs, df["t"].to_numpy(), contact, **kw)
    for i, c in enumerate(["kf_x", "kf_y", "kf_vx", "kf_vy"]):
        df[c] = est[:, i]
    df.to_csv(out_csv, index=False)
    return df


def sync_dir(raw_dir, out_dir, **kw):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for i, ep in enumerate(sorted(Path(raw_dir).glob("ep_*"))):
        stats[ep.name] = sync_episode(ep, out_dir / f"{ep.name}.csv", seed=i, **kw)
        (out_dir / f"{ep.name}.meta.json").write_text((ep / "meta.json").read_text())
    (out_dir / "sync_stats.json").write_text(json.dumps(stats, indent=1))
    return stats
