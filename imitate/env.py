# push env with fake camera
import mujoco
import numpy as np
from pathlib import Path

MODEL = Path(__file__).resolve().parents[1] / "models" / "push.xml"
CTRL_HZ = 20
CAM_HZ = 15
JS_HZ = 100
Z_PUSH = 0.23
SUCCESS_TOL = 0.03


class PushEnv:
    def __init__(self, cam_latency=0.04, cam_noise=0.002, cam_drop=0.0, seed=0):
        self.m = mujoco.MjModel.from_xml_path(str(MODEL))
        self.d = mujoco.MjData(self.m)
        self.tip = self.m.site("tip").id
        self.goal_site = self.m.site("goal").id
        self.cube_q = self.m.joint("cube").qposadr[0]
        self.pusher = self.m.geom("pusher").id
        self.cube_geom = self.m.geom("cube_geom").id
        self._f = np.zeros(6)
        names = ["yaw", "shoulder", "elbow", "wrist"]
        self.nq = len(names)
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in names])
        self.vadr = np.array([self.m.joint(n).dofadr[0] for n in names])
        self.lo, self.hi = np.array([self.m.joint(n).range for n in names]).T
        self.cam_latency, self.cam_noise, self.cam_drop = cam_latency, cam_noise, cam_drop
        self.rng = np.random.default_rng(seed)
        self.substeps = int(round(1 / CTRL_HZ / self.m.opt.timestep))

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = [0, 0.6, 1.6, 0.9]
        self.d.ctrl[:] = self.d.qpos[self.qadr]
        while True:
            cube = self.rng.uniform([0.38, -0.2], [0.6, 0.2])
            goal = self.rng.uniform([0.35, -0.25], [0.68, 0.25])
            if 0.1 < np.linalg.norm(goal - cube) < 0.25:
                break
        self.d.qpos[self.cube_q : self.cube_q + 3] = [*cube, 0.23]
        self.d.qpos[self.cube_q + 3 : self.cube_q + 7] = [1, 0, 0, 0]
        self.goal = goal
        self.m.site_pos[self.goal_site][:2] = goal
        mujoco.mj_forward(self.m, self.d)
        self.cam_buf = []
        self.next_cam = 0.0
        return self.obs()

    @property
    def t(self):
        return self.d.time

    def q(self):
        return self.d.qpos[self.qadr].copy()

    def dq(self):
        return self.d.qvel[self.vadr].copy()

    def tip_pos(self):
        return self.d.site_xpos[self.tip].copy()

    def cube_pose(self):
        p = self.d.qpos[self.cube_q : self.cube_q + 7]
        w, x, y, z = p[3:]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return np.array([p[0], p[1], yaw])

    def contact(self):
        force = 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if {c.geom1, c.geom2} == {self.pusher, self.cube_geom}:
                mujoco.mj_contactForce(self.m, self.d, i, self._f)
                force += abs(self._f[0])
        return force, float(force > 1e-6)

    def progress(self, start):
        d0 = np.linalg.norm(start - self.goal)
        d = np.linalg.norm(self.cube_pose()[:2] - self.goal)
        return float(np.clip(1 - d / max(d0, 1e-6), -1, 1))

    def camera(self):
        out = []
        while self.t + 1e-9 >= self.next_cam:
            if self.rng.random() >= self.cam_drop:
                pose = self.cube_pose() + self.rng.normal(0, self.cam_noise, 3) * [1, 1, 5]
                self.cam_buf.append((self.next_cam, self.next_cam + self.cam_latency, pose))
            self.next_cam += 1 / CAM_HZ
        ready = [b for b in self.cam_buf if b[1] <= self.t + 1e-9]
        self.cam_buf = [b for b in self.cam_buf if b[1] > self.t + 1e-9]
        return [(s, p) for s, _, p in ready]

    def step(self, q_cmd, on_substep=None):
        self.d.ctrl[:] = np.clip(q_cmd, self.lo, self.hi)
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
            if on_substep is not None:
                on_substep(self)
        return self.obs()

    def obs(self):
        return dict(t=self.t, q=self.q(), dq=self.dq(), goal=self.goal.copy())

    def success(self):
        return float(np.linalg.norm(self.cube_pose()[:2] - self.goal)) < SUCCESS_TOL

    def jac(self):
        J = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, J, None, self.tip)
        return J[:, self.vadr]
