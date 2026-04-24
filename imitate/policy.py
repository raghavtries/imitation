# mlp bc policy w/ input/output normalization baked in
import numpy as np
import torch
from torch import nn


class MLPPolicy(nn.Module):
    def __init__(self, n_in, n_out, hidden=256, depth=3, stats=None):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU()]
            d = hidden
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)
        for k in ["x_mean", "x_std", "y_mean", "y_std"]:
            n = n_in if k.startswith("x") else n_out
            v = torch.as_tensor(stats[k], dtype=torch.float32) if stats else torch.zeros(n) if "mean" in k else torch.ones(n)
            self.register_buffer(k, v)

    def forward_norm(self, x):
        return self.net((x - self.x_mean) / self.x_std)

    def forward(self, x):
        return self.forward_norm(x) * self.y_std + self.y_mean

    @torch.no_grad()
    def act(self, feat):
        return self(torch.as_tensor(np.asarray(feat, np.float32))[None])[0].numpy()

    def save(self, path, meta=None):
        torch.save(dict(state=self.state_dict(), n_in=self.net[0].in_features, n_out=self.net[-1].out_features,
                        meta=meta or {}), path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, weights_only=False)
        p = cls(ck["n_in"], ck["n_out"])
        p.load_state_dict(ck["state"])
        p.eval()
        return p
