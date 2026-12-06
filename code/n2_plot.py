"""Draft of Fig. 2c (N2, camera compensation) from n1_tables.py's n2_compensation.csv: (left) predicted / GT camera
translation vs s, scene twins solid, print twins dashed, one colour per model, scene-bootstrap 95 % CI as a band;
(right) the reprojection residual of each model's own 3D + cameras against measured RAFT motion, same encoding.
Colours: the dataviz skill's validated categorical order (slots 1-7, fixed per model).
Usage: n2_plot.py --csv n2_compensation.csv --out fig2c.png [--set tum+eth]"""
import argparse, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = [("vggt", "VGGT"), ("pi3", "π³"), ("pi3x", "Pi3X"), ("mapanything", "MapAnything"), ("da3", "DA3"),
          ("cut3r", "CUT3R"), ("dust3r", "DUSt3R")]
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--out", required=True); ap.add_argument("--set", default="tum+eth")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv)) if r["set"] == a.set and r["s"] != "s>=0.04"]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), facecolor="#fcfcfb")
    for ax, (key, ylab) in zip(axs, (("ratio", "predicted / true camera translation"),
                                     ("resid_px", "residual vs measured flow (px)"))):
        ax.set_facecolor("#fcfcfb"); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for (m, lab), c in zip(MODELS, COL):
            for twin, ls in (("scene", "-"), ("print", "--")):
                R = sorted((float(r["s"]), r) for r in rows if r["model"] == m and r["twin"] == twin)
                if not R:
                    continue
                s = np.array([x for x, _ in R])
                y, lo, hi = (np.array([float(r[f"{key}_{q}"]) for _, r in R]) for q in ("med", "lo", "hi"))
                ax.fill_between(s, lo, hi, color=c, alpha=0.12, lw=0)
                ax.plot(s, y, ls=ls, color=c, lw=1.6, marker="o", ms=3, label=lab if twin == "scene" else None)
        ax.set_xscale("log"); ax.set_xticks([0.01, 0.02, 0.04, 0.08, 0.16]); ax.set_xticklabels(["0.01", "0.02", "0.04", "0.08", "0.16"])
        ax.set_xlabel("camera translation / depth, s"); ax.set_ylabel(ylab)
        if key == "ratio":
            ax.axhline(1, color=INK2, lw=0.8)
            ax.set_ylim(bottom=0)
    h = [plt.Line2D([], [], color=INK2, ls="-", lw=1.6), plt.Line2D([], [], color=INK2, ls="--", lw=1.6)]
    leg1 = axs[1].legend(fontsize=7, frameon=False, loc="upper left", ncol=1, bbox_to_anchor=(1.01, 1.0))
    axs[1].add_artist(leg1)
    axs[1].legend(h, ["scene twin", "print twin"], fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(1.01, 0.0))
    fig.tight_layout()
    fig.savefig(a.out, dpi=200, facecolor=fig.get_facecolor())
    fig.savefig(a.out.rsplit(".", 1)[0] + ".pdf", facecolor=fig.get_facecolor())
    print("wrote", a.out)


if __name__ == "__main__":
    main()
