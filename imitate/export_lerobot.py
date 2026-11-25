# export to lerobot format
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .env import CTRL_HZ
from .topics import JOINTS

TASK = "push the cube onto the green goal"
STATE = [f"q_{j}" for j in JOINTS] + [f"dq_{j}" for j in JOINTS]
ENV = ["obj_x", "obj_y", "obj_yaw", "obj_age", "obj_valid", "kf_x", "kf_y", "kf_vx", "kf_vy", "contact_force",
       "contact_in_contact", "goal_x", "goal_y"]
ACTION = [f"a_{j}" for j in JOINTS]


def _vec(arr):
    arr = np.asarray(arr, np.float32)
    return pa.FixedSizeListArray.from_arrays(pa.array(arr.ravel()), arr.shape[1])


def _stats(x):
    x = np.asarray(x, np.float64)
    return dict(mean=x.mean(0).tolist(), std=x.std(0).tolist(), min=x.min(0).tolist(), max=x.max(0).tolist(),
                count=[len(x)])


def export(aligned_dir, out, episodes, repo_id="local/push_cube"):
    if not episodes:
        raise ValueError("no episodes to export")
    out = Path(out)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    index, ep_rows, ep_stats, all_s, all_e, all_a = 0, [], [], [], [], []
    for ei, name in enumerate(episodes):
        df = pd.read_csv(Path(aligned_dir) / f"{name}.csv")
        meta = json.loads((Path(aligned_dir) / f"{name}.meta.json").read_text())
        n = len(df)
        df["goal_x"], df["goal_y"] = meta["goal"]
        for c in ENV:
            if c not in df:
                df[c] = 0.0
        s, e, a = df[STATE].to_numpy(), df[ENV].to_numpy(), df[ACTION].to_numpy()
        phase = df["phase"].to_numpy(np.int64) if "phase" in df else np.zeros(n, np.int64)
        done = np.zeros(n, bool)
        done[-1] = True
        table = pa.table({
            "observation.state": _vec(s),
            "observation.environment_state": _vec(e),
            "action": _vec(a),
            "timestamp": pa.array((df["t"] - df["t"].iloc[0]).to_numpy(np.float32)),
            "frame_index": pa.array(np.arange(n, dtype=np.int64)),
            "episode_index": pa.array(np.full(n, ei, np.int64)),
            "index": pa.array(np.arange(index, index + n, dtype=np.int64)),
            "task_index": pa.array(np.zeros(n, np.int64)),
            "expert_phase": pa.array(phase),
            "next.done": pa.array(done),
        })
        pq.write_table(table, out / "data" / "chunk-000" / f"episode_{ei:06d}.parquet")
        ep_rows.append(dict(episode_index=ei, tasks=[TASK], length=n, source=name, success=meta["success"]))
        ep_stats.append(dict(episode_index=ei, stats={"observation.state": _stats(s),
                                                      "observation.environment_state": _stats(e), "action": _stats(a)}))
        all_s.append(s), all_e.append(e), all_a.append(a)
        index += n

    feat = lambda names: dict(dtype="float32", shape=[len(names)], names=names)
    info = dict(
        codebase_version="v2.1", robot_type="sim_arm4", total_episodes=len(episodes), total_frames=index,
        total_tasks=1, total_videos=0, total_chunks=1, chunks_size=1000, fps=CTRL_HZ,
        splits={"train": f"0:{len(episodes)}"},
        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", video_path=None,
        features={
            "observation.state": feat(STATE), "observation.environment_state": feat(ENV), "action": feat(ACTION),
            "timestamp": dict(dtype="float32", shape=[1], names=None),
            "frame_index": dict(dtype="int64", shape=[1], names=None),
            "episode_index": dict(dtype="int64", shape=[1], names=None),
            "index": dict(dtype="int64", shape=[1], names=None),
            "task_index": dict(dtype="int64", shape=[1], names=None),
            "expert_phase": dict(dtype="int64", shape=[1], names=None),
            "next.done": dict(dtype="bool", shape=[1], names=None),
        },
    )
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    (out / "meta" / "tasks.jsonl").write_text(json.dumps(dict(task_index=0, task=TASK)) + "\n")
    (out / "meta" / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ep_rows))
    (out / "meta" / "episodes_stats.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ep_stats))
    stats = {"observation.state": _stats(np.vstack(all_s)), "observation.environment_state": _stats(np.vstack(all_e)),
             "action": _stats(np.vstack(all_a))}
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=1))
    return info
