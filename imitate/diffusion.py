# conditional diffusion policy with 1d temporal unet and ddim sampling
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class SinEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        e = t.float()[:, None] * f[None]
        return torch.cat([e.sin(), e.cos()], -1)


class Block(nn.Module):
    def __init__(self, a, b, k=5, groups=8):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(a, b, k, padding=k // 2), nn.GroupNorm(groups, b), nn.Mish())

    def forward(self, x):
        return self.net(x)


class CondRes(nn.Module):
    def __init__(self, a, b, cond_dim, k=5):
        super().__init__()
        self.b0, self.b1 = Block(a, b, k), Block(b, b, k)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2 * b))
        self.res = nn.Conv1d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x, c):
        h = self.b0(x)
        s, sh = self.film(c).chunk(2, -1)
        h = h * (1 + s[..., None]) + sh[..., None]
        return self.b1(h) + self.res(x)


class Unet1D(nn.Module):
    def __init__(self, act_dim, cond_dim, dims=(64, 128, 256), k=5, tdim=64):
        super().__init__()
        self.temb = nn.Sequential(SinEmb(tdim), nn.Linear(tdim, tdim * 4), nn.Mish(), nn.Linear(tdim * 4, tdim))
        c = tdim + cond_dim
        all_dims = [act_dim, *dims]
        io = list(zip(all_dims[:-1], all_dims[1:]))
        self.downs = nn.ModuleList()
        for i, (a, b) in enumerate(io):
            last = i == len(io) - 1
            self.downs.append(nn.ModuleList([CondRes(a, b, c, k), CondRes(b, b, c, k),
                                             nn.Conv1d(b, b, 3, 2, 1) if not last else nn.Identity()]))
        m = all_dims[-1]
        self.mid = nn.ModuleList([CondRes(m, m, c, k), CondRes(m, m, c, k)])
        self.ups = nn.ModuleList()
        for a, b in reversed(io[1:]):
            self.ups.append(nn.ModuleList([CondRes(b * 2, a, c, k), CondRes(a, a, c, k), nn.ConvTranspose1d(a, a, 4, 2, 1)]))
        self.out = nn.Sequential(Block(dims[0], dims[0], k), nn.Conv1d(dims[0], act_dim, 1))

    def forward(self, x, t, cond):
        x = x.transpose(1, 2)
        g = torch.cat([self.temb(t), cond], -1)
        skips = []
        for r0, r1, down in self.downs:
            x = r1(r0(x, g), g)
            skips.append(x)
            x = down(x)
        for r in self.mid:
            x = r(x, g)
        for r0, r1, up in self.ups:
            x = torch.cat([x, skips.pop()], 1)
            x = up(r1(r0(x, g), g))
        return self.out(x).transpose(1, 2)


def cosine_alphas_bar(K, s=0.008):
    t = np.linspace(0, K, K + 1) / K
    ab = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    betas = np.clip(1 - ab[1:] / ab[:-1], 0, 0.999)
    return torch.tensor(np.cumprod(1 - betas), dtype=torch.float32)


class DiffusionPolicy(nn.Module):
    def __init__(self, n_in, horizon, act_dim=4, K=100, ddim_steps=10, stats=None, dims=(32, 64, 128)):
        super().__init__()
        self.n_in, self.horizon, self.act_dim, self.K, self.ddim_steps = n_in, horizon, act_dim, K, ddim_steps
        self.dims = tuple(dims)
        self.net = Unet1D(act_dim, n_in, dims)
        self.register_buffer("ab", cosine_alphas_bar(K))
        n_out = horizon * act_dim
        for k in ["x_mean", "x_std", "y_mean", "y_std"]:
            n = n_in if k.startswith("x") else n_out
            v = torch.as_tensor(stats[k], dtype=torch.float32) if stats else torch.zeros(n) if "mean" in k else torch.ones(n)
            self.register_buffer(k, v)
        self.meta = {}

    def norm_x(self, x):
        return (x - self.x_mean) / self.x_std

    def norm_y(self, y):
        return ((y - self.y_mean) / self.y_std).view(-1, self.horizon, self.act_dim)

    def loss(self, x, y, weight=None):
        y0 = self.norm_y(y)
        t = torch.randint(0, self.K, (len(x),), device=x.device)
        eps = torch.randn_like(y0)
        ab = self.ab[t][:, None, None]
        yt = ab.sqrt() * y0 + (1 - ab).sqrt() * eps
        err = (self.net(yt, t, self.norm_x(x)) - eps) ** 2
        return err.mean() if weight is None else (err.mean((1, 2)) * weight).sum() / weight.sum()

    @torch.no_grad()
    def sample(self, x, clip=6.0):
        cond = self.norm_x(x)
        y = torch.randn(len(x), self.horizon, self.act_dim, device=x.device)
        ts = np.linspace(self.K - 1, 0, self.ddim_steps).round().astype(int)
        for i, t in enumerate(ts):
            ab = self.ab[t]
            ab_prev = self.ab[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
            eps = self.net(y, torch.full((len(x),), int(t), device=x.device), cond)
            y0 = ((y - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-clip, clip)
            y = ab_prev.sqrt() * y0 + (1 - ab_prev).sqrt() * eps
        return y.reshape(len(x), -1) * self.y_std + self.y_mean

    @torch.no_grad()
    def act(self, feat):
        return self.sample(torch.as_tensor(np.asarray(feat, np.float32))[None])[0].numpy()

    @torch.no_grad()
    def act_batch(self, X, bs=512):
        return np.concatenate([self.sample(torch.as_tensor(X[i:i + bs])).numpy() for i in range(0, len(X), bs)])

    def save(self, path, meta=None):
        torch.save(dict(state=self.state_dict(), n_in=self.n_in, horizon=self.horizon, act_dim=self.act_dim, K=self.K,
                        ddim_steps=self.ddim_steps, dims=self.dims, meta=meta or {}), path)

    @classmethod
    def from_ckpt(cls, ck):
        p = cls(ck["n_in"], ck["horizon"], ck["act_dim"], ck["K"], ck["ddim_steps"], dims=ck.get("dims", (32, 64, 128)))
        p.load_state_dict(ck["state"])
        p.eval()
        p.meta = ck["meta"]
        return p
