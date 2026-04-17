# run c++ stream_sync over raw episodes
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build" / "stream_sync"


def sync_episode(ep_dir, out_csv, act_offset=0.0, obj_offset=0.0, obj_drop=0.0, max_age=0.25, seed=0, stamp="recv"):
    args = [str(BIN), str(ep_dir), str(out_csv), "--act_offset", str(act_offset), "--obj_offset", str(obj_offset),
            "--obj_drop", str(obj_drop), "--max_age", str(max_age), "--seed", str(seed), "--stamp", stamp]
    r = subprocess.run(args, capture_output=True, text=True, check=True)
    return json.loads(r.stdout)


def sync_dir(raw_dir, out_dir, **kw):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for i, ep in enumerate(sorted(Path(raw_dir).glob("ep_*"))):
        stats[ep.name] = sync_episode(ep, out_dir / f"{ep.name}.csv", seed=i, **kw)
        (out_dir / f"{ep.name}.meta.json").write_text((ep / "meta.json").read_text())
    (out_dir / "sync_stats.json").write_text(json.dumps(stats, indent=1))
    return stats
