from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage


@dataclass
class Walkers:
    """People walking up and down aisles. They do not yield to the robot.

    Each walker goes back and forth along a segment a->b at its own speed and pauses at both ends.
    The position is a closed form function of time, so any run can be replayed exactly.
    """

    a: np.ndarray            # (k, 2)
    b: np.ndarray            # (k, 2)
    speed: np.ndarray        # (k,)
    pause: np.ndarray        # (k,) seconds at each end
    phase: np.ndarray        # (k,) seconds
    radius: float = 0.25

    @classmethod
    def none(cls):
        z = np.zeros((0, 2))
        return cls(z, z, np.zeros(0), np.zeros(0), np.zeros(0))

    def __len__(self):
        return len(self.speed)

    def positions(self, t):
        if len(self) == 0:
            return np.zeros((0, 2))
        length = np.linalg.norm(self.b - self.a, axis=1)
        leg = length / self.speed
        period = 2 * (leg + self.pause)
        s = (t + self.phase) % period
        # walk out, wait, walk back, wait
        frac = np.where(s < leg, s / leg,
               np.where(s < leg + self.pause, 1.0,
               np.where(s < 2 * leg + self.pause, 1.0 - (s - leg - self.pause) / leg, 0.0)))
        return self.a + frac[:, None] * (self.b - self.a)


@dataclass
class World:
    width: float
    height: float
    rects: np.ndarray                       # (n, 4) x0, y0, x1, y1
    landmarks: np.ndarray                   # (m, 2)
    aisles: list = field(default_factory=list)   # free centre lines ((x0, y0), (x1, y1))
    walkers: Walkers = field(default_factory=Walkers.none)
    resolution: float = 0.1

    def __post_init__(self):
        self._grid = None
        self._dist = None

    # geometry -------------------------------------------------------------------------------

    def occupancy(self):
        if self._grid is None:
            nx, ny = int(round(self.width / self.resolution)), int(round(self.height / self.resolution))
            xs = (np.arange(nx) + 0.5) * self.resolution
            ys = (np.arange(ny) + 0.5) * self.resolution
            grid = np.zeros((ny, nx), dtype=bool)
            for x0, y0, x1, y1 in self.rects:
                ix = (xs >= x0) & (xs <= x1)
                iy = (ys >= y0) & (ys <= y1)
                grid[np.ix_(iy, ix)] = True
            self._grid = grid
        return self._grid

    def clearance_map(self):
        """Distance in metres from each cell centre to the nearest static obstacle."""
        if self._dist is None:
            self._dist = ndimage.distance_transform_edt(~self.occupancy()) * self.resolution
        return self._dist

    def to_cell(self, p):
        p = np.asarray(p, dtype=float)
        return (np.floor(p[..., 1] / self.resolution).astype(int),
                np.floor(p[..., 0] / self.resolution).astype(int))

    def to_point(self, row, col):
        return np.stack([(np.asarray(col) + 0.5) * self.resolution,
                         (np.asarray(row) + 0.5) * self.resolution], axis=-1)

    def static_distance(self, p):
        """Exact distance from points (..., 2) to the nearest rectangle edge (0 inside)."""
        p = np.asarray(p, dtype=float)[..., None, :]
        r = self.rects
        dx = np.maximum(np.maximum(r[:, 0] - p[..., 0], 0.0), p[..., 0] - r[:, 2])
        dy = np.maximum(np.maximum(r[:, 1] - p[..., 1], 0.0), p[..., 1] - r[:, 3])
        return np.sqrt(dx * dx + dy * dy).min(axis=-1)

    def clearance(self, p, t, radius):
        """Gap between a disc of the given radius and the nearest obstacle, walkers included."""
        gap = self.static_distance(p) - radius
        people = self.walkers.positions(t)
        if len(people):
            d = np.linalg.norm(np.asarray(p)[..., None, :] - people, axis=-1).min(axis=-1)
            gap = np.minimum(gap, d - radius - self.walkers.radius)
        return gap

    def raycast(self, origin, angles, max_range, t=None):
        """Range along each ray to the first rectangle (and walker if t is given)."""
        o = np.asarray(origin, dtype=float)
        d = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        d = np.where(np.abs(d) < 1e-12, 1e-12, d)
        inv = 1.0 / d
        r = self.rects
        tx1 = (r[None, :, 0] - o[0]) * inv[:, :1]
        tx2 = (r[None, :, 2] - o[0]) * inv[:, :1]
        ty1 = (r[None, :, 1] - o[1]) * inv[:, 1:]
        ty2 = (r[None, :, 3] - o[1]) * inv[:, 1:]
        tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
        hit = (tmax >= np.maximum(tmin, 0.0))
        rng = np.where(hit, np.maximum(tmin, 0.0), np.inf).min(axis=1)
        if t is not None and len(self.walkers):
            c = self.walkers.positions(t)
            f = o[None, :] - c                                   # (k, 2)
            bq = d @ f.T                                         # (n, k)
            cq = (f * f).sum(axis=1) - self.walkers.radius ** 2  # (k,)
            disc = bq * bq - cq[None, :]
            th = -bq - np.sqrt(np.maximum(disc, 0.0))
            th = np.where((disc >= 0) & (th >= 0), th, np.inf)
            rng = np.minimum(rng, th.min(axis=1))
        return np.minimum(rng, max_range)

    def visible(self, origin, points, max_range):
        """Which points have a clear line of sight from origin within range."""
        o = np.asarray(origin, dtype=float)
        delta = points - o
        dist = np.linalg.norm(delta, axis=1)
        if len(points) == 0:
            return np.zeros(0, dtype=bool)
        hit = self.raycast(o, np.arctan2(delta[:, 1], delta[:, 0]), max_range + 1.0)
        # landmarks sit on shelf corners, so allow the ray to touch the rectangle they are on
        return (dist <= max_range) & (hit >= dist - 0.05)

    def is_free(self, p, radius, margin=0.0):
        return bool(self.static_distance(p) > radius + margin)


# warehouse generator ------------------------------------------------------------------------

def warehouse(seed=0, width=24.0, height=16.0, walkers=0, landmark_keep=1.0):
    """A random warehouse: a loading area at the bottom and rows of racking cut by cross aisles.

    Reflective markers sit on the racking ends and along the walls. landmark_keep thins them out.
    """
    rng = np.random.default_rng(seed)
    wall = 0.2
    rects = [(0, 0, width, wall), (0, height - wall, width, height),
             (0, 0, wall, height), (width - wall, 0, width, height)]
    aisles = []

    dock = rng.uniform(4.5, 5.5)          # open loading area
    depth = 0.9                           # rack depth
    y = dock
    rows = []
    while True:
        aisle = rng.uniform(1.7, 2.3)
        if y + depth + aisle > height - wall - 1.2:
            break
        rows.append(y)
        y += depth + aisle
    # cross aisles split every row into segments
    n_cross = rng.integers(1, 3)
    x_lo, x_hi = 2.0, width - 2.0
    cuts = np.sort(rng.uniform(x_lo + 3.5, x_hi - 3.5, n_cross))
    while n_cross > 1 and np.min(np.diff(cuts)) < 5.0:
        cuts = np.sort(rng.uniform(x_lo + 3.5, x_hi - 3.5, n_cross))
    cross_w = rng.uniform(1.6, 2.0)
    edges = [x_lo]
    for c in cuts:
        edges += [c - cross_w / 2, c + cross_w / 2]
    edges.append(x_hi)
    racks = []
    for y0 in rows:
        for k in range(0, len(edges), 2):
            racks.append((edges[k], y0, edges[k + 1], y0 + depth))
    rects += racks

    # aisles for walkers: between consecutive rows, above the top row, and the cross aisles
    tops = [y0 + depth for y0 in rows]
    centres = [(t + n) / 2 for t, n in zip(tops[:-1], rows[1:])]
    centres.append((tops[-1] + height - wall) / 2)
    centres.insert(0, dock - 0.7)
    for yc in centres:
        aisles.append(((x_lo, yc), (x_hi, yc)))
    for c in cuts:
        aisles.append(((c, dock - 1.0), (c, height - wall - 0.8)))
    aisles.append(((1.0, 1.5), (1.0, height - 1.5)))
    aisles.append(((width - 1.0, 1.5), (width - 1.0, height - 1.5)))

    # a few pallets left in the loading area
    for _ in range(rng.integers(2, 5)):
        w, h = rng.uniform(0.8, 1.3, 2)
        x0 = rng.uniform(3.0, width - 3.0 - w)
        y0 = rng.uniform(wall + 1.2, dock - h - 1.3)
        rects.append((x0, y0, x0 + w, y0 + h))

    # markers: rack corners and every ~4 m along the walls
    marks = []
    for x0, y0, x1, y1 in racks:
        marks += [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    for x in np.arange(2.0, width - 1.0, 4.0):
        marks += [(x, wall), (x, height - wall)]
    for yy in np.arange(2.0, height - 1.0, 4.0):
        marks += [(wall, yy), (width - wall, yy)]
    marks = np.array(marks, dtype=float)
    if landmark_keep < 1.0:
        keep = rng.random(len(marks)) < landmark_keep
        marks = marks[keep]

    world = World(width, height, np.array(rects, dtype=float), marks, aisles)
    world.walkers = _walkers(rng, aisles, walkers)
    return world


def _walkers(rng, aisles, k):
    if k == 0:
        return Walkers.none()
    a, b = [], []
    for i in range(k):
        (x0, y0), (x1, y1) = aisles[rng.integers(len(aisles))]
        # at least 30% of the aisle, so nobody paces up and down on one spot
        s0 = rng.uniform(0, 0.7)
        s1 = rng.uniform(s0 + 0.3, 1.0)
        a.append((x0 + s0 * (x1 - x0), y0 + s0 * (y1 - y0)))
        b.append((x0 + s1 * (x1 - x0), y0 + s1 * (y1 - y0)))
    a, b = np.array(a), np.array(b)
    return Walkers(a, b, rng.uniform(0.5, 1.0, k), rng.uniform(1.0, 4.0, k), rng.uniform(0, 60, k))


def clear_start_time(world: World, xy, gap=1.0, limit=300.0):
    """First whole second at which no walker is within `gap` of xy (0 if none ever is)."""
    t = 0.0
    while len(world.walkers) and t < limit:
        if np.min(np.linalg.norm(world.walkers.positions(t) - np.asarray(xy)[:2], axis=1)) >= gap:
            return t
        t += 1.0
    return 0.0 if not len(world.walkers) else None


def random_free_point(world: World, rng, radius, margin=0.3):
    dist = world.clearance_map()
    rows, cols = np.nonzero(dist > radius + margin)
    i = rng.integers(len(rows))
    return world.to_point(rows[i], cols[i])
