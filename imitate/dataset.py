# features windows and phases from exported dataset
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .export_lerobot import ENV

E = {k: i for i, k in enumerate(ENV)}


@dataclass
class FeatureCfg:
    estimator: str = "kf"
    contact: bool = True
    history: int = 1
    horizon: int = 1
    contact_hist: int = 5

    def to_dict(self):
        return asdict(self)


def frame_features(state, env, chist, cfg):
    q, dq = state[:4], state[4:8]
    yaw = env[E["obj_yaw"]]
    if cfg.estimator == "kf":
        ox, oy = env[E["kf_x"]], env[E["kf_y"]]
        obj = [ox, oy, env[E["kf_vx"]], env[E["kf_vy"]]]
    else:
        ox, oy = env[E["obj_x"]], env[E["obj_y"]]
        obj = [ox, oy, min(env[E["obj_age"]], 1.0), env[E["obj_valid"]]]
    gx, gy = env[E["goal_x"]], env[E["goal_y"]]
    f = [*q, *dq, *obj, np.sin(4 * yaw), np.cos(4 * yaw), gx, gy, gx - ox, gy - oy]
    if cfg.contact:
        f += [np.log1p(env[E["contact_force"]]), *chist]
    return np.asarray(f, np.float32)


def episode_features(state, env, cfg):
    chist = deque([0.0] * cfg.contact_hist, maxlen=cfg.contact_hist)
    out = []
    for s, e in zip(state, env):
        chist.append(float(e[E["contact_in_contact"]] > 0.5))
        out.append(frame_features(s, e, list(chist), cfg))
    return np.stack(out)


def windows(F, act, q, cfg):
    n = len(F)
    X = np.stack([np.concatenate([F[max(0, t - k)] for k in range(cfg.history - 1, -1, -1)]) for t in range(n)])
    Y = np.stack([np.concatenate([act[min(n - 1, t + k)] - q[t] for k in range(cfg.horizon)]) for t in range(n)])
    return X.astype(np.float32), Y.astype(np.float32)


def contact_phase(env, pre=2, post=6):
    c = env[:, E["contact_in_contact"]] > 0.5
    ph = np.zeros(len(env), np.int64)
    if c.any():
        first = int(np.argmax(c))
        ph[max(0, first - pre):first + post] = 1
        ph[first + post:] = 2
    return ph


def load_episodes(root):
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    eps = []
    for p in sorted((root / "data").glob("chunk-*/episode_*.parquet")):
        df = pd.read_parquet(p)
        eps.append(dict(state=np.stack(df["observation.state"].to_numpy()),
                        env=np.stack(df["observation.environment_state"].to_numpy()),
                        action=np.stack(df["action"].to_numpy()), episode=int(df["episode_index"].iloc[0])))
    return info, eps


def load_with_lerobot(repo_id, root):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(repo_id, root=root)


class BCDataset(Dataset):
    def __init__(self, root, cfg=None):
        self.cfg = cfg or FeatureCfg()
        _, eps = load_episodes(root)
        xs, ys, ep, ph = [], [], [], []
        for e in eps:
            F = episode_features(e["state"], e["env"], self.cfg)
            X, Y = windows(F, e["action"], e["state"][:, :4], self.cfg)
            xs.append(X), ys.append(Y)
            ep.append(np.full(len(X), e["episode"])), ph.append(contact_phase(e["env"]))
        self.x, self.y = np.concatenate(xs), np.concatenate(ys)
        self.episode, self.phase = np.concatenate(ep), np.concatenate(ph)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), torch.from_numpy(self.y[i])


class OnlineFeatures:
    def __init__(self, cfg):
        self.cfg = cfg
        self.chist = deque([0.0] * cfg.contact_hist, maxlen=cfg.contact_hist)
        self.frames = deque(maxlen=cfg.history)

    def push(self, state, env):
        self.chist.append(float(env[E["contact_in_contact"]] > 0.5))
        f = frame_features(state, env, list(self.chist), self.cfg)
        if not self.frames:
            self.frames.extend([f] * self.cfg.history)
        self.frames.append(f)
        return np.concatenate(list(self.frames))
