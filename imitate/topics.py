# topic schema and recorder
import csv
import json
from pathlib import Path

JOINTS = ["yaw", "shoulder", "elbow", "wrist"]
TOPICS = {
    "joint_states": ["t"] + [f"q_{j}" for j in JOINTS] + [f"dq_{j}" for j in JOINTS],
    "object_pose": ["t", "recv", "x", "y", "yaw"],
    "action": ["t"] + [f"a_{j}" for j in JOINTS] + ["phase"],
    "contact": ["t", "force", "in_contact"],
    "object_truth": ["t", "x", "y", "yaw"],
}


class Recorder:
    def __init__(self, ep_dir):
        self.dir = Path(ep_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.files = {k: open(self.dir / f"{k}.csv", "w", newline="") for k in TOPICS}
        self.writers = {k: csv.writer(f, lineterminator="\n") for k, f in self.files.items()}
        for k, w in self.writers.items():
            w.writerow(TOPICS[k])
        self.counts = {k: 0 for k in TOPICS}

    def write(self, topic, values):
        assert len(values) == len(TOPICS[topic]), topic
        self.writers[topic].writerow([f"{v:.6f}" for v in values])
        self.counts[topic] += 1

    def close(self, meta):
        for f in self.files.values():
            f.close()
        meta["counts"] = self.counts
        (self.dir / "meta.json").write_text(json.dumps(meta, indent=2))
