from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import wrap
from .world import World


@dataclass(frozen=True)
class GyroSpec:
    noise_std: float = 0.005     # rad/s per sample at the control rate
    bias_std: float = 5e-4       # rad/s (0.03 deg/s) left after a standstill calibration at start up
    bias_walk: float = 2e-5      # rad/s/sqrt(s)


class Gyro:
    def __init__(self, spec: GyroSpec, rng):
        self.spec = spec
        self.rng = rng
        self.bias = spec.bias_std * rng.standard_normal()

    def measure(self, w_true, dt):
        z = w_true + self.bias + self.spec.noise_std * self.rng.standard_normal()
        self.bias += self.spec.bias_walk * np.sqrt(dt) * self.rng.standard_normal()
        return z


@dataclass(frozen=True)
class LandmarkSpec:
    """Range and bearing to reflective markers with known IDs (a camera reading fiducials,
    or a lidar picking out retro reflectors)."""

    max_range: float = 6.0
    half_fov: float = np.deg2rad(70)
    range_std: float = 0.03
    range_rel: float = 0.01
    bearing_std: float = np.deg2rad(1.0)
    detect_prob: float = 0.9
    period: int = 4              # control steps between frames (5 Hz at dt = 0.05)
    outlier_rate: float = 0.0    # chance a detection is a reflection at the wrong place

    def covariance(self, r):
        return np.diag([(self.range_std + self.range_rel * r) ** 2, self.bearing_std ** 2])


class LandmarkSensor:
    def __init__(self, spec: LandmarkSpec, rng):
        self.spec = spec
        self.rng = rng

    def measure(self, world: World, pose):
        s = self.spec
        lm = world.landmarks
        if len(lm) == 0:
            return np.zeros(0, dtype=int), np.zeros((0, 2))
        delta = lm - pose[:2]
        r = np.linalg.norm(delta, axis=1)
        b = wrap(np.arctan2(delta[:, 1], delta[:, 0]) - pose[2])
        ok = (np.abs(b) <= s.half_fov) & (r <= s.max_range) & (r > 0.1)
        idx = np.nonzero(ok)[0]
        idx = idx[world.visible(pose[:2], lm[idx], s.max_range)]
        idx = idx[self.rng.random(len(idx)) < s.detect_prob]
        r, b = r[idx], b[idx]
        r = r + (s.range_std + s.range_rel * r) * self.rng.standard_normal(len(idx))
        b = b + s.bearing_std * self.rng.standard_normal(len(idx))
        bad = self.rng.random(len(idx)) < s.outlier_rate
        if bad.any():
            r[bad] = self.rng.uniform(0.5, s.max_range, bad.sum())
            b[bad] = self.rng.uniform(-s.half_fov, s.half_fov, bad.sum())
        return idx, np.stack([r, wrap(b)], axis=1)


@dataclass(frozen=True)
class LidarSpec:
    beams: int = 72
    max_range: float = 8.0
    noise_std: float = 0.01


class Lidar:
    def __init__(self, spec: LidarSpec, rng):
        self.spec = spec
        self.rng = rng
        self.angles = np.linspace(-np.pi, np.pi, spec.beams, endpoint=False)

    def scan(self, world: World, pose, t):
        r = world.raycast(pose[:2], self.angles + pose[2], self.spec.max_range, t)
        r = r + self.spec.noise_std * self.rng.standard_normal(len(r))
        return np.clip(r, 0.0, self.spec.max_range)


def scan_points(ranges, angles, max_range):
    """Lidar returns as points in the robot frame, dropping beams that saw nothing."""
    hit = ranges < max_range - 1e-6
    return np.stack([ranges[hit] * np.cos(angles[hit]), ranges[hit] * np.sin(angles[hit])], axis=1)
