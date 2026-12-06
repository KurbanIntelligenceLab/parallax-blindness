"""Supplementary figure: the physical phone twins of all four rooms (real room, its photo on a monitor, its photo
printed on paper), each with VGGT's depth and the frozen rule's output.

Clip choice, fixed before drawing: for every room and twin type, the slide whose s is closest to 0.08 (the paper's
reference shift). This shows the monitors where the rule mostly abstains (it flattens screens only from s >= 0.21)
and the prints where it flattens, as in Table 4.
Data: frames from captures/prints_1106/run_final/_ingest/prints4_1106/sq (rooms, prints) and
data/phone_twins/twin4_1029/sq (monitors); VGGT ("base") and rule ("final") outputs copied read-only from the
cluster batches prints4_1106 and twin4_1029 into data/phone_twins/; decisions from the batches' table.json.
Run: python figS_phone_twins.py -> ../figS_phone_twins.pdf/.png
"""
import json
import os
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figcommon as fc  # noqa: E402
import figstyle  # noqa: E402

figstyle.setup()
plt.rcParams["savefig.bbox"] = "standard"
C = figstyle.C
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CAP = os.path.join(ROOT, "captures")
D = os.path.join(HERE, "..", "data", "phone_twins")
OUT = os.path.join(HERE, "..")
GLYPH = ["Arial", "Arial Unicode MS", "DejaVu Sans"]

ROOMS = ["koridor1", "kubikul1", "koridor2", "masa1"]
NAME = {"koridor1": "Corridor", "kubikul1": "Open office", "koridor2": "Lounge", "masa1": "Table by a window"}
TAB = {}
for f in (os.path.join(CAP, "prints_1106/run_final/_ingest/prints4_1106/out/table.json"),
          os.path.join(CAP, "_ingest/twin4_1029/out/table.json")):
    for r in json.load(open(f)):
        TAB.setdefault(r["clip"], r)


def pick(prefix, kind):
    """The slide (kind 'sweep') of this room and twin type whose s is closest to 0.08."""
    cands = [r for c, r in TAB.items() if c.startswith(prefix + "_") and r["kind"] == "sweep"]
    return min(cands, key=lambda r: abs(r["s"] - 0.08))


def verdict(r):
    t = r["rba"]
    return "flattened" if t.startswith("DÜZ") else ("abstains" if t.startswith("çekimser") else "kept")


def frame(clip):
    an = os.path.join(HERE, "..", "data", "anon", "twins", clip + ".png")   # 9 Nov (H18): anon_photos.py copy, if any
    if os.path.exists(an):
        return fc.to_uint8(plt.imread(an))
    for d in (os.path.join(CAP, "prints_1106/run_final/_ingest/prints4_1106/sq", clip),
              os.path.join(D, "twin4_1029/sq", clip)):
        p = os.path.join(d, "00.png")
        if os.path.exists(p):
            return fc.to_uint8(plt.imread(p))
    raise FileNotFoundError(clip)


def outputs(clip):
    for b in ("prints4_1106", "twin4_1029"):
        base = os.path.join(D, b, "out/vggt/sq/base/vggt", f"__scratch_root__captures__{b}__sq__{clip}.npz")
        if os.path.exists(base):
            fin = base.replace("/base/", "/final/")
            return (np.load(base)["depth_z"][0].astype(np.float64), np.load(fin)["depth_z"][0].astype(np.float64))
    raise FileNotFoundError(clip)


def inv(d):
    d = d.copy(); d[(d <= 0) | (d > 1e5)] = np.nan
    r = 1 / d
    return r / np.nanmedian(r)


# ------------------------------------------------------------------ layout
W = figstyle.TEXT_W
T = 0.74
G, GG = 0.03, 0.12            # gap inside a group, gap between groups
XL = 0.40                     # row labels
HEADH, SUBH, LAB = 0.16, 0.13, 0.20
H = HEADH + SUBH + 4 * (T + LAB) + 0.02
cols = []
x = XL
for grp, n in (("room", 2), ("monitor", 3), ("print", 3)):
    for i in range(n):
        cols.append((grp, i, x)); x += T + (G if i < n - 1 else GG)
fig = plt.figure(figsize=(W, H))
cmap = plt.get_cmap(figstyle.DEPTH_CMAP).copy(); cmap.set_bad("#BBBBBB")


def axes(x, y, w, h):
    ax = fig.add_axes([x / W, y / H, w / W, h / H]); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(True); s_.set_linewidth(0.4); s_.set_color(C["ink"])
    return ax


def text(x, y, s, size=6.0, color=None, ha="center", va="baseline", **kw):
    return fig.text(x / W, y / H, s, ha=ha, va=va, fontsize=size, color=color or C["ink"], **kw)


ytop = H - HEADH - SUBH
GRPNAME = {"room": "Real room", "monitor": "Its photo on a monitor", "print": "Its photo printed on paper"}
for grp in ("room", "monitor", "print"):
    xs_ = [x for g, _, x in cols if g == grp]
    text((xs_[0] + xs_[-1] + T) / 2, H - 0.12, GRPNAME[grp], 6.8, fontweight="bold")
    for i, x in enumerate(xs_):
        name, col = (("Frame 0", C["ink"]), ("VGGT", C["base"]), ("RBA-select", C["ours"]))[i]
        text(x + T / 2, ytop + 0.035, name, 6.2, color=col, fontweight="normal" if i == 0 else "bold")
log = []
for row, room in enumerate(ROOMS):
    y = ytop - (row + 1) * T - row * LAB
    text(XL - 0.06, y + T / 2, NAME[room], 6.3, ha="right", va="center", fontweight="bold", rotation=90)
    picks = {"room": pick(room, "room"), "monitor": pick(room + "monitor", "monitor"), "print": pick(room + "print", "print")}
    for grp in ("room", "monitor", "print"):
        r = picks[grp]; clip = r["clip"]
        base, fin = outputs(clip)
        rb, rf = inv(base), inv(fin)
        lo, hi = np.nanpercentile(rb, [2, 98])
        xs_ = [x for g, _, x in cols if g == grp]
        ax = axes(xs_[0], y, T, T); ax.imshow(frame(clip), interpolation="lanczos")
        ax = axes(xs_[1], y, T, T); ax.imshow(rb, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
        lab = f"$s$ = {r['s']:.2f}"
        v = verdict(r)
        PH = {"flattened": "the rule flattens it", "kept": "the rule keeps it", "abstains": "the rule abstains"}
        if grp != "room":
            ax = axes(xs_[2], y, T, T); ax.imshow(rf, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            for s_ in ax.spines.values():
                s_.set_color(C["ours"] if v == "flattened" else C["ink"]); s_.set_linewidth(1.2 if v == "flattened" else 0.4)
        text((xs_[0] + xs_[-1] + T) / 2, y - 0.05, f"{lab}: {PH[v]}", 5.8, va="top",
             color=C["ours"] if (v == "flattened" and grp != "room") else C["ink"])
        log.append((room, grp, clip, round(r["s"], 3), v, round(float(r.get("q") or np.nan), 2)))
for l_ in log:
    print(l_)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"figS_phone_twins.{ext}"), dpi=300)
print("wrote figS_phone_twins.pdf/png", W, round(H, 2))
