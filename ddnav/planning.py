from __future__ import annotations

import heapq
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .world import World

_MOVES = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class GridPlanner:
    """A* over the occupancy grid, inflated by the robot radius.

    Cells close to racking cost more (1 + weight * exp(-gap / scale) per metre), so paths keep to
    the middle of the aisles when there is room, instead of shaving every corner.
    """

    def __init__(self, world: World, radius: float, margin: float = 0.12,
                 weight: float = 2.0, scale: float = 0.3):
        self.world = world
        self.radius = radius
        dist = world.clearance_map()
        self.free = dist > radius + margin
        self.cell_cost = 1.0 + weight * np.exp(-np.maximum(dist - radius, 0.0) / scale)
        self.res = world.resolution
        self.clear_needed = radius + margin

    def _nearest_free(self, rc):
        r, c = rc
        if 0 <= r < self.free.shape[0] and 0 <= c < self.free.shape[1] and self.free[r, c]:
            return r, c
        rows, cols = np.nonzero(self.free)
        i = np.argmin((rows - r) ** 2 + (cols - c) ** 2)
        return int(rows[i]), int(cols[i])

    def astar(self, start, goal):
        """Grid path from start to goal (cells), or None. Octile distance is admissible here
        because every cell costs at least 1 per metre."""
        free, cost = self.free, self.cell_cost
        ny, nx = free.shape
        s = self._nearest_free(self.world.to_cell(start))
        g = self._nearest_free(self.world.to_cell(goal))

        def h(rc):
            dr, dc = abs(rc[0] - g[0]), abs(rc[1] - g[1])
            return (max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc))

        best = {s: 0.0}
        parent = {s: None}
        heap = [(h(s), 0.0, s)]
        closed = set()
        while heap:
            _, gs, cur = heapq.heappop(heap)
            if cur in closed:
                continue
            if cur == g:
                break
            closed.add(cur)
            r, c = cur
            for dr, dc in _MOVES:
                rr, cc = r + dr, c + dc
                if not (0 <= rr < ny and 0 <= cc < nx) or not free[rr, cc]:
                    continue
                if dr and dc and not (free[r, cc] and free[rr, c]):
                    continue          # no cutting corners diagonally
                step = math.sqrt(2) if dr and dc else 1.0
                ng = gs + step * 0.5 * (cost[r, c] + cost[rr, cc])
                nxt = (rr, cc)
                if ng < best.get(nxt, math.inf):
                    best[nxt] = ng
                    parent[nxt] = cur
                    heapq.heappush(heap, (ng + h(nxt), ng, nxt))
        if g not in parent:
            return None, math.inf
        cells = [g]
        while parent[cells[-1]] is not None:
            cells.append(parent[cells[-1]])
        return cells[::-1], best[g] * self.res

    def graph(self):
        """Same costs as a sparse graph, used to check A* against Dijkstra."""
        free, cost = self.free, self.cell_cost
        ny, nx = free.shape
        idx = np.arange(ny * nx).reshape(ny, nx)
        rows, cols, w = [], [], []
        for dr, dc in _MOVES:
            r0, r1 = max(0, -dr), ny - max(0, dr)
            c0, c1 = max(0, -dc), nx - max(0, dc)
            a = (slice(r0, r1), slice(c0, c1))
            b = (slice(r0 + dr, r1 + dr), slice(c0 + dc, c1 + dc))
            ok = free[a] & free[b]
            if dr and dc:
                ok &= free[r0:r1, c0 + dc:c1 + dc] & free[r0 + dr:r1 + dr, c0:c1]
            step = math.sqrt(2) if dr and dc else 1.0
            rows.append(idx[a][ok])
            cols.append(idx[b][ok])
            w.append((step * 0.5 * (cost[a] + cost[b]))[ok])
        n = ny * nx
        return coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()

    def dijkstra(self, start, goal):
        """Same search in compiled code (scipy), used where many plans are needed quickly."""
        if getattr(self, "_graph", None) is None:
            self._graph = self.graph()
        s = self._nearest_free(self.world.to_cell(start))
        g = self._nearest_free(self.world.to_cell(goal))
        nx = self.free.shape[1]
        gi = g[0] * nx + g[1]
        d, pred = dijkstra(self._graph, indices=s[0] * nx + s[1], return_predecessors=True)
        if not np.isfinite(d[gi]):
            return None, math.inf
        cells = [gi]
        while pred[cells[-1]] >= 0:
            cells.append(int(pred[cells[-1]]))
        return [divmod(c, nx) for c in cells[::-1]], d[gi] * self.res

    # smoothing ------------------------------------------------------------------------------

    def segment_clear(self, a, b, need):
        n = max(2, int(np.linalg.norm(b - a) / (0.5 * self.res)) + 1)
        pts = a + np.linspace(0, 1, n)[:, None] * (b - a)
        r, c = self.world.to_cell(pts)
        ny, nx = self.free.shape
        if (r < 0).any() or (c < 0).any() or (r >= ny).any() or (c >= nx).any():
            return False
        return bool((self.world.clearance_map()[r, c] >= need).all())

    def plan(self, start, goal, spacing=0.1, shortcut_clearance=0.45, search="astar"):
        """Planned path as points spaced `spacing` apart, from start to goal, or None.

        The grid path is shortened by skipping to the furthest point still in line of sight, but only
        through space with `shortcut_clearance` to spare, so it still keeps off the racking."""
        cells, _ = (self.astar if search == "astar" else self.dijkstra)(start, goal)
        if cells is None:
            return None
        pts = self.world.to_point(np.array([c[0] for c in cells]), np.array([c[1] for c in cells]))
        pts = np.vstack([np.asarray(start, float)[:2], pts, np.asarray(goal, float)[:2]])
        keep = [0]
        i = 0
        need = max(self.clear_needed, shortcut_clearance)
        while i < len(pts) - 1:
            j = len(pts) - 1
            while j > i + 1 and not self.segment_clear(pts[i], pts[j], need):
                j -= 1
            keep.append(j)
            i = j
        return resample(pts[keep], spacing)


def resample(pts, spacing):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-9:
        return pts[:1].copy()
    q = np.linspace(0.0, s[-1], max(2, int(math.ceil(s[-1] / spacing)) + 1))
    return np.stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])], axis=1)


def path_length(pts):
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) if len(pts) > 1 else 0.0
