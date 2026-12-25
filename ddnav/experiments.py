from __future__ import annotations

import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from .control import DWA, PurePursuit
from .nav import Setup, errors, localisation_run, run, tour
from .planning import GridPlanner
from .sensors import LandmarkSpec
from .world import random_free_point, warehouse

ESTIMATORS = ["wheels", "wheels+gyro", "ekf", "ekf+scale"]
CONTROLLERS = ["pure pursuit", "DWA", "RL policy"]
START = (2.0, 1.2)


def pmap(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


# localisation ---------------------------------------------------------------------------------

def _loc_job(job):
    m, keep, outlier, estimators = job
    world = warehouse(m, landmark_keep=keep)
    planner = GridPlanner(world, 0.2)
    route = tour(world, planner, START)
    setup = Setup(marks=LandmarkSpec(outlier_rate=outlier))
    out = localisation_run(world, route, estimators, setup, seed=m)
    t = out["t"]
    every = int(round(1.0 / setup.robot.dt))
    res = {"map": m, "keep": keep, "outlier": outlier, "duration": float(t[-1]),
           "distance": float(np.linalg.norm(np.diff(out["truth"][:, :2], axis=0), axis=1).sum()),
           "landmarks": int(len(world.landmarks)), "series": {"t": t[::every].tolist()}, "est": {}}
    for name in estimators:
        pos, head = errors(out, name)
        r = out[name]
        res["est"][name] = {
            "rmse": float(np.sqrt(np.mean(pos ** 2))), "max": float(pos.max()), "final": float(pos[-1]),
            "head_rmse_deg": float(np.degrees(np.sqrt(np.mean(head ** 2)))),
            "nees": float(np.mean(r["nees"])), "nis": float(np.mean(r["nis"])) if len(r["nis"]) else None,
            "detections": int(len(r["nis"])), "rejected": int(r["rejected"]),
        }
        res["series"][name] = {"pos": pos[::every].tolist(), "nees": r["nees"][::every].tolist(),
                               "sigma": np.sqrt(r["P"][::every, 0] + r["P"][::every, 1]).tolist(),
                               "bias": r["x"][::every, 3].tolist(), "bias_sd": np.sqrt(r["P"][::every, 3]).tolist(),
                               "scale": r["x"][::every, 4].tolist(), "scale_sd": np.sqrt(r["P"][::every, 4]).tolist()}
    res["series"]["truth_bias"] = out["truth"][::every, 3].tolist()
    res["series"]["truth_scale"] = out["truth"][::every, 4].tolist()
    return res


def localisation(maps=20, workers=4):
    jobs = [(m, 1.0, 0.0, ESTIMATORS) for m in range(maps)]
    return pmap(_loc_job, jobs, workers)


def landmark_sweep(maps=10, keeps=(1.0, 0.5, 0.25, 0.1), outliers=(0.0, 0.1, 0.3), workers=4):
    est = ["ekf", "ekf no gate", "ekf+scale"]
    jobs = [(m, k, o, est) for k in keeps for o in outliers for m in range(maps)]
    rows = pmap(_loc_job, jobs, workers)
    for r in rows:
        r.pop("series")
    return rows


def nees_bounds(n_runs, dof=3, p=0.95):
    a = (1 - p) / 2
    return chi2.ppf(a, dof * n_runs) / n_runs, chi2.ppf(1 - a, dof * n_runs) / n_runs


# navigation -----------------------------------------------------------------------------------

def task(m, walkers=0, min_dist=6.0):
    """The test delivery for map m: random start pose and a goal at least min_dist away."""
    world = warehouse(m, walkers=walkers)
    rng = np.random.default_rng(50_000 + m)
    while True:
        a = random_free_point(world, rng, 0.2, 0.4)
        b = random_free_point(world, rng, 0.2, 0.4)
        if np.linalg.norm(a - b) >= min_dist:
            break
    start = np.array([*a, rng.uniform(-np.pi, np.pi)])
    # walkers start away from the robot
    return world, start, b


_POLICY = {}


def controller(name, policy=None):
    if name == "pure pursuit":
        return PurePursuit()
    if name == "DWA":
        return DWA()
    if name == "RL policy":
        from .rl import RLController, load_policy
        if policy not in _POLICY:
            _POLICY[policy] = load_policy(policy)
        return RLController(_POLICY[policy])
    raise KeyError(name)


def _nav_job(job):
    import torch
    torch.set_num_threads(1)
    m, ctrl, est, walkers, policy, setup_kw = job
    world, start, goal = task(m, walkers)
    planner = GridPlanner(world, 0.2)
    setup = Setup(**setup_kw) if setup_kw else Setup()
    r = run(world, planner, start, goal, controller(ctrl, policy), est, setup, seed=m)
    r.update(map=m, controller=ctrl, estimator=est, walkers=walkers)
    return r


def navigation(maps=60, controllers=CONTROLLERS, estimators=("truth", "ekf+scale", "wheels+gyro"),
               walkers=(0, 8), policy=None, workers=4):
    jobs = [(m, c, e, w, policy, None) for w in walkers for c in controllers for e in estimators
            for m in range(maps)]
    return pmap(_nav_job, jobs, workers)


def crowd(maps=60, controllers=CONTROLLERS, walkers=(0, 4, 8, 12, 16), policy=None, workers=4):
    jobs = [(m, c, "ekf+scale", w, policy, None) for w in walkers for c in controllers for m in range(maps)]
    return pmap(_nav_job, jobs, workers)


# statistics -----------------------------------------------------------------------------------

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def outcome_table(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    table = []
    for g, rs in groups.items():
        n = len(rs)
        st = [r["status"] for r in rs]
        ok = [r for r in rs if r["status"] == "success"]
        row = dict(zip(keys, g))
        row["n"] = n
        for s in ("success", "hit racking", "hit person", "wrong place", "timeout"):
            row[s] = wilson(st.count(s), n)
        row["time"] = float(np.mean([r["time"] for r in ok])) if ok else float("nan")
        row["min_clearance"] = float(np.median([r["min_clearance"] for r in rs]))
        gaps = [r["min_person_gap"] for r in rs if np.isfinite(r["min_person_gap"])]
        row["person_gap"] = float(np.median(gaps)) if gaps else float("nan")
        row["contact"] = float(np.mean([r["min_person_gap"] < 0 for r in rs]))
        row["pos_rmse"] = float(np.mean([r["pos_rmse"] for r in rs]))
        table.append(row)
    return table


def save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        raise TypeError(type(o))

    clean = [{k: v for k, v in r.items() if k not in ("trace", "path")} for r in obj] if isinstance(obj, list) else obj
    path.write_text(json.dumps(clean, default=default))
