"""Supplementary Fig. 7 (Sec. "Detection curves against classical plane tests"): prints flattened against real scenes
flattened, every threshold swept (VGGT; top TUM, bottom ETH3D; bands 0 < s < 0.04, s >= 0.04, s = 0.01).

9 Nov 2026 (H9): a re-draw of pilot/src/d1_curves.py figures(), first figure only, from the CSVs it saved in
ops/reports/D1_data/ (no number is recomputed; d1_curves.py and the data are not changed). Changes against the old
supp_d1_curves.pdf: no suptitle (it carried internal names and sat, clipped, in the PDF text layer); legend and axis
texts in the paper's words, each starting with a capital ("threshold" for tc, "regional threshold" for lambda_max,
"set on the development data" for the dev pick). Curves, markers, colours and layout are those of d1_curves.py.
Gated families use the paper's gate (the F9 gate in d1_curves.py). Vertical lines: FPR 0.5 / 1 / 2 / 5 %.
Run: python figS_d1_curves_v3.py -> ../supp_d1_curves_v3.pdf/.png
11 Nov 2026 (v3): same curves on a smaller canvas (8.6 x 6.3 in instead of 12 x 7.2) and a two-column legend, so that
the legend and axis texts are about 7 pt at the printed width (they were about 5 pt; mock review round 3).
"""
import csv
import os
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
D1 = os.path.join(ROOT, "ops", "reports", "D1_data")
OUT = os.path.join(HERE, "..")

SETS = ("oodtum", "oodeth")
SNAME = {"oodtum": "TUM", "oodeth": "ETH3D"}
BANDS = ("small", "large", "s0.01")
BLAB = {"small": "0 < $s$ < 0.04", "large": "$s$ ≥ 0.04", "s0.01": "$s$ = 0.01"}
FPRS = (0.005, 0.01, 0.02, 0.05)
FAMS = ("RBA tau", "RBA lam_max", "SIFT + gate", "RAFT + gate", "SIFT", "RAFT H")
COL = {"RBA": "#2a78d6", "SIFT": "#eb6834", "RAFT": "#1baf7a"}
STYLE = {"RBA tau": (COL["RBA"], "-", 2.0), "RBA lam_max": (COL["RBA"], (0, (4, 2)), 1.6), "SIFT + gate": (COL["SIFT"], "-", 2.0),
         "RAFT + gate": (COL["RAFT"], "-", 2.0), "SIFT": (COL["SIFT"], (0, (1, 1.5)), 1.6), "RAFT H": (COL["RAFT"], (0, (1, 1.5)), 1.6)}
LABEL = {"RBA tau": "RBA-select, τ swept", "RBA lam_max": "RBA-select, regional threshold swept",
         "SIFT + gate": "SIFT plane test + our gate", "RAFT + gate": "RAFT plane test + our gate",
         "SIFT": "SIFT plane test, ungated (flattens rotations)",
         "RAFT H": "RAFT homography inliers, ungated (flattens rotations)"}
# point name in d1_points.csv -> (family, marker, size)
MARK = {"RBA-select (frozen rule, F9 gate) = Table 2": ("RBA tau", "*", 13),
        "SIFT + gate, tc 0.1, F9 gate": ("SIFT + gate", "o", 7),
        "RAFT + gate, tc 0.01, F9 gate": ("RAFT + gate", "s", 7),
        "SIFT, tc 0.1 = Table 2": ("SIFT", "D", 6),
        "RAFT + gate, dev pick on the full sweep, F9 gate": ("RAFT + gate", "s", 7)}


def read_csv(path):
    with open(path) as f:
        return list(csv.reader(f))


def curves(st):
    """family -> {column: array}, rows in the saved order (thresholds descending), as d1_curves.curve_table."""
    rows = read_csv(os.path.join(D1, f"d1_curve_f9_{st}.csv"))
    hdr, out = rows[0], {}
    for r in rows[1:]:
        d = out.setdefault(r[0], {k: [] for k in hdr[2:]})
        for k, v in zip(hdr[2:], r[2:]):
            d[k].append(float(v))
    return {f: {k: np.array(v) for k, v in d.items()} for f, d in out.items()}


def points():
    rows = read_csv(os.path.join(D1, "d1_points.csv"))
    return {(r[0], r[1]): [r[0], r[1]] + [float(x) if x not in ("", "nan") else np.nan for x in r[2:]] for r in rows[1:]}


def raft_dev_threshold():
    log = open(os.path.join(D1, "d1_log.txt")).read()
    return float(re.search(r"house criterion on ooddev over the full sweep \(F9 gate\): flat when off-plane fraction <= ([0-9.]+)",
                           log).group(1))


def main():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                         "pdf.fonttype": 42})   # TrueType, as figstyle.py; the old file had Type 3 fonts
    pts, dev = points(), raft_dev_threshold()
    bidx = {b: i for i, b in enumerate(BANDS)}
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 6.3), sharey=True)   # v3: smaller canvas, so the text is ~7 pt in print
    for i, st in enumerate(SETS):
        cur = curves(st)
        for j, band in enumerate(BANDS):
            ax = axes[i, j]
            for f in FPRS:
                ax.axvline(100 * f, color="#d6d5d0", lw=0.8, zorder=0)
            for fam in FAMS:
                cols = cur[fam]
                x = np.r_[0, cols[f"fpr_{band}"]] * 100
                y = np.r_[0, cols[f"tpr_{band}"]] * 100
                c, ls, lw = STYLE[fam]
                ax.step(x, y, where="post", color=c, ls=ls, lw=lw, label=LABEL[fam], zorder=2)
            for nm, (fam, mk, ms) in MARK.items():
                r = pts[(st, nm)]
                k = 2 + 6 * bidx[band]
                tpr, fpr = r[k], r[k + 3]
                c = STYLE[fam][0]
                face = "white" if (fam == "SIFT" or "dev pick" in nm) else c
                ax.plot(100 * fpr, 100 * tpr, mk, ms=ms, mfc=face, mec="white" if face != "white" else c,
                        mew=1.2 if face != "white" else 1.5, zorder=4, clip_on=False)
            ax.set_xlim(0, 2 if band == "large" else 10)
            ax.set_ylim(0, 100)
            ax.set_title(f"{SNAME[st]}, {BLAB[band]}" + (" (FPR axis 0–2%)" if band == "large" else ""), fontsize=10,
                         color="#0b0b0b", loc="left")
            if i == 1:
                ax.set_xlabel("Real scenes flattened, FPR (%)")
            if j == 0:
                ax.set_ylabel("Prints flattened, TPR (%)")
            ax.grid(axis="y", color="#ecebe8", lw=0.6)
    h, l = axes[0, 0].get_legend_handles_labels()
    h += [Line2D([], [], marker="*", ls="", ms=12, mfc=COL["RBA"], mec="white"),
          Line2D([], [], marker="o", ls="", ms=7, mfc=COL["SIFT"], mec="white"),
          Line2D([], [], marker="s", ls="", ms=7, mfc=COL["RAFT"], mec="white"),
          Line2D([], [], marker="D", ls="", ms=6, mfc="white", mec=COL["SIFT"], mew=1.5),
          Line2D([], [], marker="s", ls="", ms=7, mfc="white", mec=COL["RAFT"], mew=1.5)]
    l += ["Frozen RBA-select (τ = 5000, regional threshold 0.3)", "SIFT + gate, threshold 0.1", "RAFT + gate, threshold 0.01",
          "SIFT, threshold 0.1", f"RAFT + gate, threshold set on the development data ({dev:.3f})"]
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, -0.005), columnspacing=1.2,
               handlelength=1.8, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.19, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"supp_d1_curves_v3.{ext}"), dpi=180, bbox_inches="tight")
    print("wrote supp_d1_curves_v3.pdf/png; RAFT dev threshold", dev)


if __name__ == "__main__":
    main()
