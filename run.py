"""Experiments for the warehouse navigation study. Run `python run.py all` to redo everything."""
from __future__ import annotations

import argparse

import json
import time
from pathlib import Path

import numpy as np

from ddnav import experiments as ex
from ddnav import plots
from ddnav.nav import localisation_run, tour
from ddnav.planning import GridPlanner
from ddnav.world import warehouse

OUT = Path(__file__).parent / "results"
RL_SEEDS = (0, 1, 2)
RL_STEPS = 3_000_000


def _log(msg):
    print(msg, flush=True)


N_ENVS = 4          # training environments, fixed so the PPO batch is the same on any machine


def policies(out):
    """(seed, path) of every trained policy."""
    found = [(s, out / "policy" / f"seed{s}" / "policy.zip") for s in RL_SEEDS]
    return [(s, str(p)) for s, p in found if p.exists()]


def done(a, name):
    """Finished experiments are kept, so a rerun after a disconnect carries on (--force redoes them)."""
    if (a.out / name).exists() and not a.force:
        _log(f"{name} already there, skipped")
        return True
    return False


def cmd_localisation(a):
    if done(a, "localisation.json"):
        return
    t = time.time()
    rows = ex.localisation(a.maps, a.workers)
    ex.save(rows, a.out / "localisation.json")
    _log(f"localisation: {len(rows)} tours in {time.time() - t:.0f} s")


def cmd_landmarks(a):
    if done(a, "landmarks.json"):
        return
    t = time.time()
    rows = ex.landmark_sweep(max(4, a.maps // 2), workers=a.workers)
    ex.save(rows, a.out / "landmarks.json")
    _log(f"landmark sweep: {len(rows)} tours in {time.time() - t:.0f} s")


def cmd_train(a):
    from ddnav.rl import train_policy
    for s in a.seeds:
        d = a.out / "policy" / f"seed{s}"
        if (d / "policy.zip").exists():
            _log(f"policy seed {s} already trained")
            continue
        train_policy(d, seed=s, steps=a.steps, n_envs=N_ENVS, log=_log)


def _rl_rows(fn, pols, **kw):
    rows = []
    for seed, p in pols:
        rs = fn(controllers=["RL policy"], policy=p, **kw)
        for r in rs:
            r["policy_seed"] = seed
        rows += rs
    return rows


def cmd_navigation(a):
    if done(a, "navigation.json"):
        return
    t = time.time()
    rows = ex.navigation(a.maps, controllers=["pure pursuit", "DWA"], workers=a.workers)
    rows += _rl_rows(ex.navigation, policies(a.out), maps=a.maps, workers=a.workers)
    ex.save(rows, a.out / "navigation.json")
    _log(f"navigation: {len(rows)} deliveries in {time.time() - t:.0f} s")


def cmd_crowd(a):
    if done(a, "crowd.json"):
        return
    t = time.time()
    rows = ex.crowd(a.maps, controllers=["pure pursuit", "DWA"], workers=a.workers)
    rows += _rl_rows(ex.crowd, policies(a.out), maps=a.maps, workers=a.workers)
    ex.save(rows, a.out / "crowd.json")
    _log(f"crowd: {len(rows)} deliveries in {time.time() - t:.0f} s")


def _load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def cmd_plots(a):
    out = a.out
    loc = _load(out / "localisation.json")
    if loc:
        plots.localisation_errors(loc, out / "localisation_error.png")
        plots.calibration(loc, out / "calibration.png")
        world = warehouse(3)
        route = tour(world, GridPlanner(world, 0.2), ex.START)
        run = localisation_run(world, route, ["wheels", "wheels+gyro", "ekf+scale"], seed=3)
        plots.localisation_map(world, route, run, out / "tour_map.png")
    lm = _load(out / "landmarks.json")
    if lm:
        plots.landmark_sweep(lm, out / "landmarks.png")
    nav = _load(out / "navigation.json")
    if nav:
        table = ex.outcome_table(nav, ["controller", "estimator", "walkers"])
        for w in sorted({r["walkers"] for r in table}):
            plots.outcome_bars(table, out / f"navigation_{w}people.png", w)
    cr = _load(out / "crowd.json")
    if cr:
        plots.crowd_curves(ex.outcome_table(cr, ["controller", "walkers"]), out / "crowd.png")
    prog = {}
    for s in RL_SEEDS:
        f = out / "policy" / f"seed{s}" / "progress.csv"
        if f.exists():
            prog[s] = np.loadtxt(f, delimiter=",", skiprows=1)
    if prog:
        plots.training_curves(prog, out / "rl_training.png")
    _log("plots written")


def cmd_animate(a):
    from ddnav.nav import run
    m, walkers = a.anim_map, 10
    world, start, goal = ex.task(m, walkers)
    planner = GridPlanner(world, 0.2)
    pols = policies(a.out)
    names = ["pure pursuit", "DWA"] + (["RL policy"] if pols else [])
    res = {}
    for n in names:
        res[n] = run(world, planner, start, goal, ex.controller(n, pols[0][1] if pols else None), "ekf+scale",
                     seed=m, trace=True)
        _log(f"  {n}: {res[n]['status']} {res[n]['time']:.1f} s")
    plots.animate(world, res, a.out / "delivery.gif")


def fmt_p(t):
    p, lo, hi = t
    return f"{100 * p:.0f}% ({100 * lo:.0f} to {100 * hi:.0f})"


def cmd_summary(a):
    out = a.out
    lines = ["# Results", ""]
    loc = _load(out / "localisation.json")
    if loc:
        lines += [f"## Localisation over {len(loc)} inspection tours "
                  f"(mean {np.mean([r['distance'] for r in loc]):.0f} m, {np.mean([r['duration'] for r in loc]):.0f} s)", "",
                  "| estimator | RMSE (m) | max (m) | final (m) | heading RMSE (deg) | mean NEES | mean NIS |",
                  "|---|---|---|---|---|---|---|"]
        for name in ex.ESTIMATORS:
            e = [r["est"][name] for r in loc]
            nis = [x["nis"] for x in e if x["nis"] is not None]
            lines.append(f"| {name} | {np.median([x['rmse'] for x in e]):.3f} | {np.median([x['max'] for x in e]):.3f} | "
                         f"{np.median([x['final'] for x in e]):.3f} | {np.median([x['head_rmse_deg'] for x in e]):.2f} | "
                         f"{np.mean([x['nees'] for x in e]):.2f} | {np.mean(nis) if nis else float('nan'):.2f} |")
        lo, hi = ex.nees_bounds(len(loc))
        lines += ["", f"Medians over tours; NEES averaged. Consistent NEES is 3, 95% band for the average of "
                      f"{len(loc)} runs: {lo:.2f} to {hi:.2f}.", ""]
    lm = _load(out / "landmarks.json")
    if lm:
        lines += ["## Marker density and reflections (median RMSE, m)", "",
                  "| markers kept | reflections | EKF no gate | EKF | EKF + scale |", "|---|---|---|---|---|"]
        for k in sorted({r["keep"] for r in lm}, reverse=True):
            for o in sorted({r["outlier"] for r in lm}):
                rs = [r for r in lm if r["keep"] == k and r["outlier"] == o]
                v = [np.median([r["est"][n]["rmse"] for r in rs]) for n in ["ekf no gate", "ekf", "ekf+scale"]]
                lines.append(f"| {k * 100:.0f}% | {o * 100:.0f}% | " + " | ".join(f"{x:.3f}" for x in v) + " |")
        lines.append("")
    for fname, keys, title in (("navigation.json", ["controller", "estimator", "walkers"], "Navigation"),
                               ("crowd.json", ["controller", "walkers"], "Crowd sweep (EKF + scale)")):
        rows = _load(out / fname)
        if not rows:
            continue
        table = ex.outcome_table(rows, keys)
        lines += [f"## {title}", "", "| " + " | ".join(keys) + " | n | success | wrong place | hit racking | hit person | "
                  "timeout | contact | time (s) | median clearance (m) |",
                  "|" + "---|" * (len(keys) + 9)]
        for r in table:
            lines.append("| " + " | ".join(str(r[k]) for k in keys) + f" | {r['n']} | {fmt_p(r['success'])} | "
                         f"{100 * r['wrong place'][0]:.0f}% | {100 * r['hit racking'][0]:.0f}% | {100 * r['hit person'][0]:.0f}% | "
                         f"{100 * r['timeout'][0]:.0f}% | {100 * r['contact']:.0f}% | {r['time']:.1f} | {r['min_clearance']:.2f} |")
        rl = [r for r in rows if r["controller"] == "RL policy"]
        if rl:
            per = ex.outcome_table(rl, keys + ["policy_seed"])
            lines += ["", "RL policy per training seed:", "", "| " + " | ".join(keys) + " | seed | success | hit person | hit racking |",
                      "|" + "---|" * (len(keys) + 4)]
            for r in per:
                lines.append("| " + " | ".join(str(r[k]) for k in keys) + f" | {r['policy_seed']} | {fmt_p(r['success'])} | "
                             f"{100 * r['hit person'][0]:.0f}% | {100 * r['hit racking'][0]:.0f}% |")
        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    _log("\n".join(lines))


COMMANDS = {"localisation": cmd_localisation, "landmarks": cmd_landmarks, "train": cmd_train,
            "navigation": cmd_navigation, "crowd": cmd_crowd, "plots": cmd_plots, "animate": cmd_animate,
            "summary": cmd_summary}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=[*COMMANDS, "all"])
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--maps", type=int, default=60)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=list(RL_SEEDS))
    p.add_argument("--steps", type=int, default=RL_STEPS)
    p.add_argument("--anim-map", type=int, default=7)
    p.add_argument("--force", action="store_true", help="redo experiments whose results already exist")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "all":
        maps = a.maps
        for c in ["localisation", "landmarks", "train", "navigation", "crowd", "plots", "animate", "summary"]:
            a.maps = min(maps, 20) if c in ("localisation", "landmarks") else maps
            _log(f"== {c}")
            COMMANDS[c](a)
    else:
        COMMANDS[a.command](a)


if __name__ == "__main__":
    main()
