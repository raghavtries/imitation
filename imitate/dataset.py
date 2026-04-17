# bc dataset from exported lerobot dir. features + delta joint targets
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def features(state, env):
    q, dq = state[..., :4], state[..., 4:8]
    ox, oy, yaw, age, valid, gx, gy = [env[..., i] for i in range(7)]
    return np.concatenate([
        q, dq,
        np.stack([ox, oy, np.sin(4 * yaw), np.cos(4 * yaw), np.minimum(age, 1.0), valid, gx, gy, gx - ox, gy - oy], -1),
    ], -1).astype(np.float32)


def load_frames(root):
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    dfs = [pd.read_parquet(p) for p in sorted((root / "data").glob("chunk-*/episode_*.parquet"))]
    df = pd.concat(dfs, ignore_index=True)
    state = np.stack(df["observation.state"].to_numpy())
    env = np.stack(df["observation.environment_state"].to_numpy())
    act = np.stack(df["action"].to_numpy())
    return info, df, state, env, act


def load_with_lerobot(repo_id, root):
    # optional path when lerobot is installed
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset(repo_id, root=root)


class BCDataset(Dataset):
    def __init__(self, root):
        _, df, state, env, act = load_frames(root)
        self.x = features(state, env)
        self.y = (act - state[:, :4]).astype(np.float32)
        self.episode = df["episode_index"].to_numpy()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return torch.from_numpy(self.x[i]), torch.from_numpy(self.y[i])
