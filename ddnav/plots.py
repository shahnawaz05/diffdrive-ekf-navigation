from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, Rectangle

from .experiments import nees_bounds

INK = "#1f2430"
MUTED = "#6b7280"
GRID = "#e5e7eb"
EST_COLOR = {"wheels": "#b45309", "wheels+gyro": "#a855f7", "ekf": "#2563eb", "ekf+scale": "#059669",
             "ekf no gate": "#dc2626", "truth": INK}
EST_LABEL = {"wheels": "wheel odometry", "wheels+gyro": "wheels + gyro", "ekf": "EKF (landmarks)",
             "ekf+scale": "EKF + wheel scale", "ekf no gate": "EKF, no gate", "truth": "true pose"}
CTRL_COLOR = {"pure pursuit": "#2563eb", "DWA": "#d97706", "RL policy": "#059669"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def draw_world(ax, world, landmarks=True, aisles=False):
    for x0, y0, x1, y1 in world.rects:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#9ca3af", lw=0))
    if landmarks and len(world.landmarks):
        ax.plot(*world.landmarks.T, "^", ms=4, color="#f59e0b", mec="#92400e", mew=0.5, label="markers", zorder=3)
    if aisles:
        for (a, b) in world.aisles:
            ax.plot([a[0], b[0]], [a[1], b[1]], ":", color=MUTED, lw=0.6)
    ax.set_xlim(0, world.width)
    ax.set_ylim(0, world.height)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])


def cov_ellipse(ax, xy, P, color, n_sigma=3.0):
    vals, vecs = np.linalg.eigh(P)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * n_sigma * np.sqrt(np.maximum(vals[::-1], 0))
    ax.add_patch(Ellipse(xy, w, h, angle=ang, fill=False, color=color, lw=0.8))


def localisation_map(world, route, out, path):
    """Where each estimator thinks the robot went on one inspection tour."""
    fig, ax = plt.subplots(figsize=(10, 6.8))
    draw_world(ax, world)
    tru = out["truth"]
    ax.plot(*tru[:, :2].T, color=INK, lw=1.6, label=EST_LABEL["truth"], zorder=4)
    for name in ["wheels", "wheels+gyro", "ekf+scale"]:
        x = out[name]["x"]
        ax.plot(*x[:, :2].T, color=EST_COLOR[name], lw=1.1, label=EST_LABEL[name], zorder=5)
    ax.plot(*tru[0, :2], "o", color=INK, ms=7, zorder=6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, fontsize=9)
    d = np.linalg.norm(np.diff(tru[:, :2], axis=0), axis=1).sum()
    ax.set_title(f"One inspection tour, {d:.0f} m and {out['t'][-1]:.0f} s: where each estimator thinks the robot went")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def localisation_errors(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    names = [n for n in ["wheels", "wheels+gyro", "ekf", "ekf+scale"] if n in rows[0]["series"]]
    n = min(len(r["series"]["t"]) for r in rows)
    t = np.array(rows[0]["series"]["t"][:n])
    for name in names:
        e = np.array([r["series"][name]["pos"][:n] for r in rows])
        med = np.median(e, axis=0)
        lo, hi = np.percentile(e, [10, 90], axis=0)
        ax.plot(t, med, color=EST_COLOR[name], label=EST_LABEL[name])
        ax.fill_between(t, lo, hi, color=EST_COLOR[name], alpha=0.15, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("time on the tour (s)")
    ax.set_ylabel("position error (m)")
    ax.set_title(f"Position error, median and 10 to 90% over {len(rows)} warehouses")
    ax.legend(fontsize=9)
    ax = axes[1]
    lo_b, hi_b = nees_bounds(len(rows))
    for name in names:
        e = np.array([r["series"][name]["nees"][:n] for r in rows]).mean(axis=0)
        ax.plot(t, e, color=EST_COLOR[name], label=EST_LABEL[name], lw=1.1)
    ax.axhspan(lo_b, hi_b, color="#d1fae5", alpha=0.8, lw=0, label="95% band if consistent")
    ax.axhline(3, color=MUTED, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.3)
    ax.set_xlim(left=5)
    ax.set_xlabel("time on the tour (s)")
    ax.set_ylabel("average NEES (3 dof)")
    ax.set_title("Does the filter know how wrong it is?")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibration(rows, path):
    """Gyro bias and wheel scale estimates against the truth, for a few runs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for r in rows[:4]:
        s = r["series"]
        t = np.array(s["t"])
        n = len(t)
        for ax, key, truth, scale in ((axes[0], "bias", s["truth_bias"], np.degrees(1.0)),
                                      (axes[1], "scale", s["truth_scale"], 100.0)):
            est = np.array(s["ekf+scale"][key][:n])
            sd = np.array(s["ekf+scale"][key + "_sd"][:n])
            off = 1.0 if key == "scale" else 0.0
            line, = ax.plot(t, (est - off) * scale, lw=1.1)
            ax.fill_between(t, (est - 2 * sd - off) * scale, (est + 2 * sd - off) * scale, color=line.get_color(), alpha=0.12, lw=0)
            ax.plot(t, (np.array(truth[:n]) - off) * scale, ls="--", color=line.get_color(), lw=1.0)
    axes[0].set_ylabel("gyro bias (deg/s)")
    axes[0].set_title("Gyro bias: estimate (solid, 2 sigma band) against truth (dashed)")
    axes[1].set_ylabel("wheel radius error (%)")
    axes[1].set_title("Common wheel scale, learnt from the markers")
    for ax in axes:
        ax.set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def landmark_sweep(rows, path):
    keeps = sorted({r["keep"] for r in rows}, reverse=True)
    outs = sorted({r["outlier"] for r in rows})
    fig, axes = plt.subplots(1, len(outs), figsize=(4.2 * len(outs), 3.8), sharey=True)
    for ax, o in zip(np.atleast_1d(axes), outs):
        for name in ["ekf no gate", "ekf", "ekf+scale"]:
            med, lo, hi = [], [], []
            for k in keeps:
                v = np.array([r["est"][name]["rmse"] for r in rows if r["keep"] == k and r["outlier"] == o])
                med.append(np.median(v))
                lo.append(np.percentile(v, 25))
                hi.append(np.percentile(v, 75))
            ax.errorbar(np.array(keeps) * 100, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], marker="o",
                        ms=4, capsize=2, color=EST_COLOR[name], label=EST_LABEL[name])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([k * 100 for k in keeps])
        ax.set_xticklabels([f"{k * 100:.0f}" for k in keeps])
        ax.invert_xaxis()
        ax.set_xlabel("markers kept (%)")
        ax.set_title(f"{o * 100:.0f}% of detections are reflections")
    np.atleast_1d(axes)[0].set_ylabel("position RMSE over the tour (m)")
    np.atleast_1d(axes)[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def outcome_bars(table, path, walkers):
    rows = [r for r in table if r["walkers"] == walkers]
    ctrls = [c for c in CTRL_COLOR if any(r["controller"] == c for r in rows)]
    ests = [e for e in ["truth", "ekf+scale", "wheels+gyro"] if any(r["estimator"] == e for r in rows)]
    parts = [("success", "#059669"), ("wrong place", "#a855f7"), ("hit racking", "#6b7280"),
             ("hit person", "#dc2626"), ("timeout", "#f59e0b")]
    fig, ax = plt.subplots(figsize=(11, 4.0))
    xt, xl = [], []
    x = 0
    for c in ctrls:
        for e in ests:
            r = next(r for r in rows if r["controller"] == c and r["estimator"] == e)
            bottom = 0
            for key, col in parts:
                p = r[key][0]
                ax.bar(x, p * 100, bottom=bottom, color=col, width=0.8, label=key if x == 0 else None)
                bottom += p * 100
            p, lo, hi = r["success"]
            # Wilson bounds at p = 0 or 1 can land a rounding error on the wrong side of p
            ax.errorbar(x, p * 100, yerr=[[100 * max(p - lo, 0.0)], [100 * max(hi - p, 0.0)]],
                        color=INK, capsize=2, lw=0.8)
            xt.append(x)
            short = {"truth": "true pose", "ekf+scale": "EKF + scale", "wheels+gyro": "wheels + gyro"}[e]
            xl.append(f"{c}\n{short}")
            x += 1
        x += 0.6
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylabel("deliveries (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Outcome of {rows[0]['n']} deliveries in unseen warehouses, {walkers} people walking (95% Wilson interval on success)")
    ax.legend(ncol=5, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def crowd_curves(table, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    keys = [("success", "delivered (%)"), ("hit person", "drove into a person (%)"), ("time", "time per delivery (s)")]
    for ax, (key, label) in zip(axes, keys):
        for c, col in CTRL_COLOR.items():
            rs = sorted([r for r in table if r["controller"] == c], key=lambda r: r["walkers"])
            if not rs:
                continue
            wk = [r["walkers"] for r in rs]
            if key == "time":
                ax.plot(wk, [r["time"] for r in rs], "o-", color=col, label=c, ms=4)
            else:
                p = np.array([r[key][0] for r in rs]) * 100
                lo = np.array([r[key][1] for r in rs]) * 100
                hi = np.array([r[key][2] for r in rs]) * 100
                ax.plot(wk, p, "o-", color=col, label=c, ms=4)
                ax.fill_between(wk, lo, hi, color=col, alpha=0.12, lw=0)
        ax.set_xlabel("people walking in the aisles")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=9)
    axes[0].set_title("Deliveries made")
    axes[1].set_title("Collisions the robot caused")
    axes[2].set_title("Speed (successful deliveries)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def training_curves(progress, path):
    """progress: {seed: array of rows (steps, episodes, success, collision, timeout, return, s)}"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for seed, a in progress.items():
        axes[0].plot(a[:, 0] / 1e6, a[:, 2] * 100, lw=1.1, label=f"seed {seed}")
        axes[1].plot(a[:, 0] / 1e6, a[:, 3] * 100, lw=1.1, label=f"seed {seed}")
    axes[0].set_ylabel("success, last 200 episodes (%)")
    axes[1].set_ylabel("collision, last 200 episodes (%)")
    axes[0].set_title("RL local policy: training success")
    axes[1].set_title("Training collisions")
    for ax in axes:
        ax.set_xlabel("environment steps (millions)")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def animate(world, results, path, fps=20, every=2):
    """Side by side replay of the same delivery with different controllers."""
    import matplotlib.animation as animation

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.0))
    axes = np.atleast_1d(axes)
    artists = []
    T = max(len(r["trace"]) for r in results.values())
    for ax, (name, r) in zip(axes, results.items()):
        draw_world(ax, world, landmarks=False)
        ax.plot(*r["path"].T, ":", color=MUTED, lw=1.0)
        ax.set_title(f"{name}: {r['status']} in {r['time']:.0f} s", fontsize=10)
        trail, = ax.plot([], [], color=CTRL_COLOR.get(name, INK), lw=1.4)
        body = Circle((0, 0), 0.2, color=CTRL_COLOR.get(name, INK), zorder=5)
        ax.add_patch(body)
        nose, = ax.plot([], [], color="white", lw=1.5, zorder=6)
        people = [Circle((0, 0), world.walkers.radius, color="#dc2626", alpha=0.85, zorder=4) for _ in range(len(world.walkers))]
        for p in people:
            ax.add_patch(p)
        artists.append((r, trail, body, nose, people))

    def frame(k):
        out = []
        for r, trail, body, nose, people in artists:
            tr = r["trace"]
            i = min(k * every, len(tr) - 1)
            x, y, th = tr[i, 1:4]
            trail.set_data(tr[:i + 1, 1], tr[:i + 1, 2])
            body.center = (x, y)
            nose.set_data([x, x + 0.2 * np.cos(th)], [y, y + 0.2 * np.sin(th)])
            for c, q in zip(people, world.walkers.positions(r["t0"] + tr[i, 0])):
                c.center = tuple(q)
            out += [trail, body, nose, *people]
        return out

    fig.tight_layout()
    anim = animation.FuncAnimation(fig, frame, frames=T // every, blit=True)
    anim.save(path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
