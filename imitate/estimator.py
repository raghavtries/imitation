# kalman filter for object pos vel from delayed camera msgs
import numpy as np


class ObjectKF:
    def __init__(self, r=0.003, q_free=0.05, q_contact=3.0, adaptive=True, tau=None):
        self.r, self.q_free, self.q_contact, self.adaptive, self.tau = r, q_free, q_contact, adaptive, tau
        self.reset()

    def reset(self):
        self.x = None
        self.P = None
        self.t = None
        self.yaw = 0.0

    def _F(self, dt, contact):
        F = np.eye(4)
        if self.tau and not contact:
            k = np.exp(-dt / self.tau)
            F[0, 2] = F[1, 3] = self.tau * (1 - k)
            F[2, 2] = F[3, 3] = k
        else:
            F[0, 2] = F[1, 3] = dt
        return F

    def _Q(self, dt, contact):
        q = self.q_contact if (self.adaptive and contact) else self.q_free
        G = np.zeros((4, 2))
        G[0, 0] = G[1, 1] = 0.5 * dt * dt
        G[2, 0] = G[3, 1] = dt
        return q * q * G @ G.T

    def _predict(self, x, P, dt, contact):
        F = self._F(dt, contact)
        return F @ x, F @ P @ F.T + self._Q(dt, contact)

    def update(self, stamp, z, contact=False):
        if self.x is None:
            self.x = np.array([z[0], z[1], 0.0, 0.0])
            self.P = np.diag([self.r ** 2, self.r ** 2, 0.25, 0.25])
            self.t, self.yaw = stamp, z[2]
            return
        if stamp <= self.t:
            return
        x, P = self._predict(self.x, self.P, stamp - self.t, contact)
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1
        S = H @ P @ H.T + np.eye(2) * self.r ** 2
        K = P @ H.T @ np.linalg.inv(S)
        self.x = x + K @ (np.asarray(z[:2]) - H @ x)
        self.P = (np.eye(4) - K @ H) @ P
        self.t, self.yaw = stamp, z[2]

    def estimate(self, t, contact=False):
        if self.x is None:
            return np.zeros(4), False
        x, _ = self._predict(self.x, self.P, max(t - self.t, 0.0), contact)
        return x, True


def recent(contact, window=2):
    c = np.asarray(contact, bool)
    return np.array([c[max(0, i - window + 1):i + 1].any() for i in range(len(c))])


def track(msgs, times, contact, window=8, **kw):
    contact = recent(contact, window)
    kf = ObjectKF(**kw)
    out = np.zeros((len(times), 4))
    j = 0
    for i, t in enumerate(times):
        while j < len(msgs) and msgs[j]["recv"] <= t + 1e-9:
            kf.update(msgs[j]["t"], (msgs[j]["x"], msgs[j]["y"], msgs[j]["yaw"]), bool(contact[i]))
            j += 1
        out[i] = kf.estimate(t, bool(contact[i]))[0]
    return out
