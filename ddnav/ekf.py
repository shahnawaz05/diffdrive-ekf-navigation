from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from .robot import DiffDrive, wrap
from .sensors import GyroSpec, LandmarkSpec


@dataclass(frozen=True)
class EstimatorConfig:
    """Which sensors the estimator uses and what it estimates.

    gyro:       heading from the gyro instead of the difference of the wheels
    landmarks:  correct with range and bearing to known markers
    bias:       estimate the gyro bias (only observable with landmarks)
    scale:      estimate a common wheel radius scale factor
    gate:       reject landmark detections whose NIS exceeds the chi square bound
    """

    gyro: bool = True
    landmarks: bool = True
    bias: bool = True
    scale: bool = False
    gate: bool = True
    gate_prob: float = 0.99
    slip: float = 0.02           # assumed random slip per unit of wheel travel
    scale_std: float = 0.01      # assumed common wheel radius error
    wheel_std: float = 0.002     # assumed extra error per wheel


PRESETS = {
    "wheels": EstimatorConfig(gyro=False, landmarks=False, bias=False),
    # the bias cannot be observed without landmarks, but carrying it keeps the covariance honest
    "wheels+gyro": EstimatorConfig(gyro=True, landmarks=False, bias=True),
    "ekf": EstimatorConfig(),
    "ekf+scale": EstimatorConfig(scale=True),
    "ekf no gate": EstimatorConfig(gate=False),
}


class PoseEKF:
    """EKF on (x, y, theta, gyro bias, wheel scale).

    The bias and scale states are always carried; when they are not estimated their rows are frozen
    (zero process noise and no correlation), so all presets share one code path.
    """

    def __init__(self, cfg: EstimatorConfig, robot: DiffDrive, gyro: GyroSpec, marks: LandmarkSpec,
                 landmarks, pose0, pose_std=(0.05, 0.05, np.deg2rad(2.0))):
        self.cfg = cfg
        self.p = robot
        self.gyro = gyro
        self.marks = marks
        self.landmarks = np.asarray(landmarks, dtype=float)
        self.x = np.array([*pose0, 0.0, 1.0], dtype=float)
        sb = gyro.bias_std if cfg.bias else 0.0
        sk = cfg.scale_std if cfg.scale else 0.0
        self.P = np.diag([*np.square(pose_std), sb ** 2, sk ** 2])
        self.gate = chi2.ppf(cfg.gate_prob, 2)
        self.nis = []          # (nis, accepted) for every detection
        self.rejected = 0

    @property
    def pose(self):
        return self.x[:3].copy()

    # prediction -----------------------------------------------------------------------------

    def motion(self, state, u):
        """Midpoint odometry step. u = (left travel, right travel, gyro rate)."""
        sl, sr, g = u
        x, y, th, b, k = state
        ds = k * 0.5 * (sl + sr)
        dth = (g - b) * self.p.dt if self.cfg.gyro else k * (sr - sl) / self.p.track
        thm = th + 0.5 * dth
        return np.array([x + ds * np.cos(thm), y + ds * np.sin(thm), wrap(th + dth), b, k])

    def jacobians(self, state, u):
        """d motion / d state and d motion / d u."""
        p, dt = self.p, self.p.dt
        sl, sr, g = u
        x, y, th, b, k = state
        s_nom = 0.5 * (sl + sr)
        ds = k * s_nom
        dth = (g - b) * dt if self.cfg.gyro else k * (sr - sl) / p.track
        thm = th + 0.5 * dth
        c, s = np.cos(thm), np.sin(thm)
        F = np.eye(5)
        F[0, 2], F[1, 2] = -ds * s, ds * c
        F[0, 4], F[1, 4] = s_nom * c, s_nom * s
        # noise inputs: left travel, right travel, gyro rate
        G = np.zeros((5, 3))
        if self.cfg.gyro:
            F[0, 3], F[1, 3], F[2, 3] = 0.5 * ds * s * dt, -0.5 * ds * c * dt, -dt
            G[0, :2], G[1, :2] = 0.5 * k * c, 0.5 * k * s
            G[0, 2], G[1, 2], G[2, 2] = -0.5 * ds * s * dt, 0.5 * ds * c * dt, dt
        else:
            F[0, 4] -= 0.5 * ds * s * (sr - sl) / p.track
            F[1, 4] += 0.5 * ds * c * (sr - sl) / p.track
            F[2, 4] = (sr - sl) / p.track
            jl = np.array([0.5 * k * c + 0.5 * ds * s * k / p.track, 0.5 * k * s - 0.5 * ds * c * k / p.track, -k / p.track])
            jr = np.array([0.5 * k * c - 0.5 * ds * s * k / p.track, 0.5 * k * s + 0.5 * ds * c * k / p.track, k / p.track])
            G[:3, 0], G[:3, 1] = jl, jr
        return F, G

    def predict(self, d_ticks, gyro_rate):
        cfg, p, dt = self.cfg, self.p, self.p.dt
        per_tick = 2 * np.pi * p.wheel_radius / p.encoder_ticks
        sl, sr = np.asarray(d_ticks, dtype=float) * per_tick
        u = (sl, sr, gyro_rate)
        F, G = self.jacobians(self.x, u)
        k = self.x[4]
        s_nom = 0.5 * (sl + sr)
        ds = k * s_nom
        thm = self.x[2] + 0.5 * ((gyro_rate - self.x[3]) * dt if cfg.gyro else k * (sr - sl) / p.track)
        c, s = np.cos(thm), np.sin(thm)
        # wheel travel noise: slip plus encoder quantisation
        var_l = (cfg.slip * sl) ** 2 + per_tick ** 2 / 6
        var_r = (cfg.slip * sr) ** 2 + per_tick ** 2 / 6
        Qu = np.diag([var_l, var_r, self.gyro.noise_std ** 2])
        Q = G @ Qu @ G.T
        if cfg.bias:
            Q[3, 3] += self.gyro.bias_walk ** 2 * dt
        if cfg.scale:
            Q[4, 4] += 1e-10
        else:
            # An unknown radius error is a constant, so its effect grows linearly with distance.
            # A filter that does not estimate it can only treat it as extra white noise.
            jk = F[:3, 4].copy()
            Q[:3, :3] += (cfg.scale_std ** 2 + 0.5 * cfg.wheel_std ** 2) * np.outer(jk, jk)
        if not cfg.gyro:
            # the difference of the two radii turns the robot; no state for it, so inflate Q
            jd = np.array([-0.5 * ds * s, 0.5 * ds * c, 1.0]) * (s_nom / p.track)
            Q[:3, :3] += 2 * cfg.wheel_std ** 2 * np.outer(jd, jd)
        if not cfg.bias:
            F[:, 3] = 0.0
            F[3, 3] = 1.0
        if not cfg.scale:
            F[:, 4] = 0.0
            F[4, 4] = 1.0
        self.x = self.motion(self.x, u)
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    # correction -----------------------------------------------------------------------------

    @staticmethod
    def measurement(state, landmark):
        """Predicted range and bearing to a landmark, and the Jacobian."""
        dx, dy = landmark[0] - state[0], landmark[1] - state[1]
        q = dx * dx + dy * dy
        r = np.sqrt(q)
        H = np.zeros((2, 5))
        H[0, :2] = -dx / r, -dy / r
        H[1, :3] = dy / q, -dx / q, -1.0
        return np.array([r, wrap(np.arctan2(dy, dx) - state[2])]), H

    def update(self, ids, z):
        if not self.cfg.landmarks:
            return
        for i, (r_meas, b_meas) in zip(ids, z):
            h, H = self.measurement(self.x, self.landmarks[i])
            nu = np.array([r_meas - h[0], wrap(b_meas - h[1])])
            S = H @ self.P @ H.T + self.marks.covariance(r_meas)
            nis = float(nu @ np.linalg.solve(S, nu))
            ok = (not self.cfg.gate) or nis <= self.gate
            self.nis.append((nis, ok))
            if not ok:
                self.rejected += 1
                continue
            K = self.P @ H.T @ np.linalg.inv(S)
            if not self.cfg.bias:
                K[3] = 0.0
            if not self.cfg.scale:
                K[4] = 0.0
            self.x = self.x + K @ nu
            self.x[2] = wrap(self.x[2])
            I_KH = np.eye(5) - K @ H
            self.P = I_KH @ self.P @ I_KH.T + K @ self.marks.covariance(r_meas) @ K.T
            self.P = 0.5 * (self.P + self.P.T)


def nees(est_pose, P, true_pose):
    e = np.array(true_pose[:3], dtype=float) - est_pose[:3]
    e[2] = wrap(e[2])
    return float(e @ np.linalg.solve(P[:3, :3], e))
