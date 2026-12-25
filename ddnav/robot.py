from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


@dataclass(frozen=True)
class DiffDrive:
    """A small warehouse robot: two driven wheels and a caster.

    Commands are body velocities (v, w). They are turned into wheel speeds, limited in speed and
    acceleration like a real motor driver would, and integrated exactly for constant wheel speeds.
    """

    wheel_radius: float = 0.05      # m
    track: float = 0.30             # m between the wheels
    radius: float = 0.20            # m, footprint used for collisions
    wheel_speed_max: float = 12.0   # rad/s, about 0.6 m/s at the rim
    wheel_accel_max: float = 30.0   # rad/s^2
    encoder_ticks: int = 1024       # per wheel revolution
    dt: float = 0.05                # s, control period

    @property
    def v_max(self) -> float:
        return self.wheel_speed_max * self.wheel_radius

    @property
    def w_max(self) -> float:
        return 2 * self.v_max / self.track

    def wheels_from_body(self, v, w):
        r, b = self.wheel_radius, self.track
        return (v - 0.5 * b * w) / r, (v + 0.5 * b * w) / r

    def body_from_wheels(self, wl, wr):
        r, b = self.wheel_radius, self.track
        return 0.5 * r * (wl + wr), r * (wr - wl) / b

    def limit(self, wl, wr, wl_prev, wr_prev):
        # scale both wheels together so the turn radius is kept when one wheel saturates
        m = np.maximum(np.maximum(np.abs(wl), np.abs(wr)) / self.wheel_speed_max, 1.0)
        wl, wr = wl / m, wr / m
        dmax = self.wheel_accel_max * self.dt
        wl = wl_prev + np.clip(wl - wl_prev, -dmax, dmax)
        wr = wr_prev + np.clip(wr - wr_prev, -dmax, dmax)
        return wl, wr


def integrate(pose, v, w, dt):
    """Exact unicycle motion for constant (v, w) over dt. Works on (..., 3) arrays."""
    pose = np.asarray(pose, dtype=float)
    x, y, th = pose[..., 0], pose[..., 1], pose[..., 2]
    small = np.abs(w) < 1e-6
    w_safe = np.where(small, 1.0, w)
    th2 = th + w * dt
    x2 = np.where(small, x + v * dt * np.cos(th + 0.5 * w * dt), x + v / w_safe * (np.sin(th2) - np.sin(th)))
    y2 = np.where(small, y + v * dt * np.sin(th + 0.5 * w * dt), y - v / w_safe * (np.cos(th2) - np.cos(th)))
    return np.stack([x2, y2, wrap(th2)], axis=-1)


@dataclass(frozen=True)
class Slip:
    """What makes wheel odometry drift on a real floor.

    common_std: radius error shared by both wheels, fixed for a run (payload squashing the tyres,
                wear); it makes every distance a bit too long or short
    wheel_std:  extra error per wheel; the difference between the two bends straight lines
    noise:      random slip as a fraction of each wheel's travel per step
    """

    common_std: float = 0.01
    wheel_std: float = 0.002
    noise: float = 0.02


class Robot:
    """Ground truth state plus the encoder readings the robot would see."""

    def __init__(self, params: DiffDrive, pose, slip: Slip, rng: np.random.Generator):
        self.p = params
        self.pose = np.array(pose, dtype=float)
        self.rng = rng
        self.slip = slip
        # true effective radii differ from the nominal one, so the odometry has a systematic error
        self.radius_scale = 1.0 + slip.common_std * rng.standard_normal() + slip.wheel_std * rng.standard_normal(2)
        self.wl = self.wr = 0.0
        self.v = self.w = 0.0
        self.ticks = np.zeros(2, dtype=np.int64)
        self._angle = np.zeros(2)

    def step(self, v_cmd, w_cmd):
        p = self.p
        wl, wr = p.wheels_from_body(v_cmd, w_cmd)
        self.wl, self.wr = p.limit(wl, wr, self.wl, self.wr)
        # encoders count shaft rotation; the ground sees it through slip and the true radius
        self._angle += np.array([self.wl, self.wr]) * p.dt
        ticks = np.floor(self._angle / (2 * math.pi) * p.encoder_ticks).astype(np.int64)
        d_ticks = ticks - self.ticks
        self.ticks = ticks
        travel = np.array([self.wl, self.wr]) * p.dt * p.wheel_radius * self.radius_scale
        travel *= 1.0 + self.slip.noise * self.rng.standard_normal(2)
        v = 0.5 * (travel[0] + travel[1]) / p.dt
        w = (travel[1] - travel[0]) / p.track / p.dt
        self.pose = integrate(self.pose, v, w, p.dt)
        self.v, self.w = v, w
        return d_ticks
