# scripted pushing expert. dls ik on tip, phase machine. noise knob for demo quality
import numpy as np

from .env import Z_PUSH

HALF, R = 0.03, 0.02
Z_HIGH = 0.32


class Expert:
    def __init__(self, noise=0.0, max_step=0.03, seed=0):
        self.noise, self.max_step = noise, max_step
        self.rng = np.random.default_rng(seed)
        self.phase = "approach"

    def reset(self):
        self.phase = "approach"

    def ik(self, env, target):
        p = env.tip_pos()
        e = target - p
        n = np.linalg.norm(e)
        if n > self.max_step:
            e *= self.max_step / n
        J = env.jac()
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e)
        return env.q() + dq

    def act(self, env):
        if env.success():
            self.phase = "hold"
            return env.q()
        c = env.cube_pose()[:2]
        g = env.goal
        d = (g - c) / (np.linalg.norm(g - c) + 1e-9)
        behind = c - d * (HALF + R + 0.03)
        tip = env.tip_pos()
        lat = np.cross(np.append(d, 0), np.append(tip[:2] - c, 0))[2]

        if self.phase == "approach":
            target = np.array([*behind, Z_HIGH])
            if np.linalg.norm(tip[:2] - behind) < 0.015:
                self.phase = "descend"
        elif self.phase == "descend":
            target = np.array([*behind, Z_PUSH])
            if abs(tip[2] - Z_PUSH) < 0.01:
                self.phase = "push"
        elif self.phase == "push":
            target = np.array([*(c + d * 0.03), Z_PUSH])
            if abs(lat) > 0.02 or np.dot(tip[:2] - c, d) > 0:
                self.phase = "retreat"
        else:
            target = np.array([*tip[:2], Z_HIGH])
            if tip[2] > Z_HIGH - 0.02:
                self.phase = "approach"

        q_cmd = self.ik(env, target)
        if self.noise > 0:
            q_cmd += self.rng.normal(0, self.noise, q_cmd.shape)
        return q_cmd
