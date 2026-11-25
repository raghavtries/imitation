# scripted push expert can approach from either side
import numpy as np

from .env import Z_PUSH

HALF, R = 0.03, 0.02
Z_HIGH = 0.32
SIDE_OFF = 0.1
PHASES = {"approach": 0, "side": 1, "behind": 2, "push": 3, "retreat": 4, "hold": 5}


class Expert:
    def __init__(self, noise=0.0, max_step=0.03, p_side=0.0, seed=0):
        self.noise, self.max_step, self.p_side = noise, max_step, p_side
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.phase = "approach"
        self.side = -1 if self.rng.random() < self.p_side else 1

    @property
    def phase_id(self):
        return PHASES[self.phase]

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
        perp = np.array([-d[1], d[0]]) * self.side
        behind = c - d * (HALF + R + 0.03)
        side = c + perp * SIDE_OFF - d * 0.03
        tip = env.tip_pos()
        lat = np.cross(np.append(d, 0), np.append(tip[:2] - c, 0))[2]

        if self.phase == "approach":
            target = np.array([*side, Z_HIGH])
            if np.linalg.norm(tip[:2] - side) < 0.02:
                self.phase = "side"
        elif self.phase == "side":
            target = np.array([*side, Z_PUSH])
            if abs(tip[2] - Z_PUSH) < 0.012:
                self.phase = "behind"
        elif self.phase == "behind":
            target = np.array([*behind, Z_PUSH])
            if np.linalg.norm(tip[:2] - behind) < 0.015:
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
