"""Pilot figure: how often each model gives the prior-favoured answer on incongruent trials,
as a function of the evidence level, for every family (small multiples, shared y)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Q = sys.argv[1]
out = sys.argv[2]
MODELS = ["vggt", "pi3", "mapanything", "da3"]
NAMES = {"vggt": "VGGT", "pi3": "π³", "mapanything": "MapAnything", "da3": "DA3"}
COL = {"vggt": "#2a78d6", "pi3": "#eb6834", "mapanything": "#1baf7a", "da3": "#eda100"}   # validated slots 1-4
MK = {"vggt": "o", "pi3": "s", "mapanything": "^", "da3": "D"}
INK, INK2, GRID = "#1f1f1e", "#5f5e5a", "#e6e5e0"


def load(name):
    p = os.path.join(Q, name)
    return json.load(open(p)) if os.path.exists(p) else None


panels = []
f1 = load("f1.json")
if f1:
    panels.append(("F1  flat print shown with parallax", "baseline / depth  (s)",
                   {m: ([c["s"] for c in f1[m]["curve"]], [c["p_prior_on_incongruent"] for c in f1[m]["curve"]]) for m in MODELS if m in f1},
                   "print reported as 3D"))
f2 = load("f2.json")
if f2:
    panels.append(("F2  dot bowl vs dome (dots)", "field of view (deg)",
                   {m: ([c["fov"] for c in f2[m]["dots"]["curve"]], [c["p_convex_on_bowl"] for c in f2[m]["dots"]["curve"]]) for m in MODELS if m in f2 and "dots" in f2[m]},
                   "bowl reported as dome"))
for fn, title in [("f3.json", "F3  hollow face, shaded"), ("f3tex.json", "F3  hollow face, texture only")]:
    d = load(fn)
    if d:
        panels.append((title, "baseline / distance  (s)",
                       {m: ([c["s"] for c in d[m]["curve"]], [c["p_prior_on_incongruent"] for c in d[m]["curve"]]) for m in MODELS if m in d},
                       "hollow reported as convex"))

fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), sharey=True)
axes = np.atleast_1d(axes)
for ax, (title, xl, series, yl) in zip(axes, panels):
    xs_all = sorted({x for xs, _ in series.values() for x in xs})
    has0 = any(x <= 0 for x in xs_all)
    pos0 = min(x for x in xs_all if x > 0) / 2.5
    for m, (xs, ys) in series.items():
        xp = [x if x > 0 else pos0 for x in xs]
        ax.plot(xp, ys, color=COL[m], lw=2, marker=MK[m], ms=7, mec="white", mew=1.5, label=NAMES[m], zorder=3)
    ax.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_xscale("log")
    ticks = ([pos0] if has0 else []) + [x for x in xs_all if x > 0]
    ax.set_xticks(ticks)
    ax.set_xticklabels((["0"] if has0 else []) + [f"{x:g}" for x in xs_all if x > 0], fontsize=8, color=INK2, rotation=0)
    ax.minorticks_off()
    ax.set_ylim(-0.04, 1.04)
    ax.set_title(title, fontsize=10, color=INK, loc="left", pad=16)
    ax.text(0.0, 1.015, "y = " + yl, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel(xl, fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
axes[0].set_ylabel("P(prior-favoured answer)\non incongruent trials", fontsize=9, color=INK2)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(out, dpi=170, facecolor="white")
print("saved", out)
