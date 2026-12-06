"""Fig. 3 v6 (10 Nov 2026, DRAFT, not in the paper): v5 plus a measured row on top of (a): one real-frame TUM print twin
(fig3_teddy: tum-fr3-teddy_1029, s = 0.08): frame 0, the true depth (a plane) and VGGT's depth, inverse depth over its median, shared colour
scale (VGGT 2-98th percentile); VGGT's camera path length over the true one from stats.json (fig1_teaser.path_len_ratio).
No tags (author, 10 Nov); the model and print colour is purple throughout.
Fig. 3 v5 (10 Nov 2026): v4 with one addition, the true flat surface drawn dashed under the model's relief in (a).
Fig. 3 v4 (Sec. 3.4, one column), 7 Nov 2026: why the error hides, and the cameras compensating.

Same data as fig3_know_tell.py, redrawn for readability and in the style of Fig. 2 v2:
(a) Inside the network the evidence is there: linear-probe AUROC (print vs scene twin, s = 0.04) by relative block depth
    for VGGT and pi3 (diag_data.load_b), against the outputs (confidence, depth flatness: band) and randomly
    initialised networks (dashed). Lines are labelled at their ends; the region where the probe separates is shaded.
(b) Camera compensation across shifts: predicted / true camera translation on scene and print twins at s = 0.01-0.16,
    median over seven models (six until v6; VGGT-Omega added in v7, 11 Nov 2026) with the range across them shaded, and VGGT's print line dashed (N2,
    ops/reports/n1/n2_compensation.csv). DUSt3R is left out: its global alignment inflates the motion on both twins
    (scene 1.2-3.8x); the caption says so. v3 (arrow plot at s = 0.04, all seven) is fig3_know_tell_v3.py.
(a) Bas-relief sketch, as in v3.
Run: python fig3_know_tell_v2.py -> ../fig3_know_tell_v2.pdf/.png; prints every plotted number.
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_data as dd  # noqa: E402
import figstyle  # noqa: E402

# ---- Eight models (11 Nov 2026): VGGT-Omega added after VGGT (Table 1 order). The shared module is patched here so
# that the older figure scripts, which use seven models, keep working unchanged.
dd.KEYS = ['vggt', 'vggt_omega', 'pi3', 'pi3x', 'mapanything', 'da3', 'cut3r', 'dust3r']
dd.NAMES['vggt_omega'] = 'VGGT-\u03a9'
dd.MARK['vggt_omega'] = '*'

figstyle.setup()
FONT = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "Liberation Sans"
plt.rcParams.update({"font.family": FONT, "savefig.bbox": "standard", "mathtext.fontset": "custom",
                     "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold"})
C, INK = dict(figstyle.C), figstyle.C["ink"]
C["base"] = "#5B3A8C"                                   # model / print colour: purple, as the depth maps (author, 10 Nov)
OUT = os.path.join(HERE, "..")
LAB = 6.0

# ------------------------------------------------------------------ data
B = dd.B
R = {}
for row in csv.DictReader(open(dd.ROOT + "ops/reports/n1/n2_compensation.csv")):
    if row["set"] == "tum+eth" and row["s"] != "s>=0.04":
        R[row["model"], float(row["s"]), row["twin"]] = (float(row["ratio_med"]), float(row["ratio_lo"]), float(row["ratio_hi"]))
S_SHOW = 0.04
ratio = {m: {tw: R[m, S_SHOW, tw] for tw in ("print", "scene")} for m in dd.KEYS}
ref_vals = [B[n]["ref"][k] for n in B for k in ("conf_auroc", "flat_auroc")]
rand_max = max(c.max() for n in B for c in B[n]["ctrl"])

# ------------------------------------------------------------------ layout
W = figstyle.COL_W
DH = 1.16                                               # extra height for the measured row of (a)
H = 3.62 + DH
fig = plt.figure(figsize=(W, H))
XL = 0.62
axb = fig.add_axes([0.52 / W, 0.30 / H, (W - 0.52 - 0.08) / W, 1.16 / H])


def head(y, letter, s, sub=None):
    fig.text(0.02 / W, y / H, letter, fontsize=7, fontweight="bold", va="top", color=INK)
    fig.text(0.24 / W, y / H, s, fontsize=6.8, va="top", color=INK, fontweight="bold")
    if sub:
        fig.text(0.24 / W, (y - 0.13) / H, sub, fontsize=5.8, va="top", color=dd.GREY_TXT)


# ------------------------------------------------------------------ (a) why the error hides: bas-relief ambiguity
# A top-down sketch computed with a pinhole camera (f = 1) looking along +y; nothing here is data.
#   Truth: a flat print at depth 1, the camera slides by B.
#   The model: a deep relief (a room: nearer in the middle), the camera slides by only B / 5 and turns by theta, chosen
#   so that the mean image motion matches. The remaining difference is the small parallax RBA-select measures.
B, SHRINK = 0.40, 5.0
XS = np.linspace(-0.62, 0.62, 7)                       # sample points across the view
relief = lambda x: 1.0 - 0.30 * np.exp(-(x / 0.33) ** 2) - 0.10 * np.exp(-((x - 0.45) / 0.12) ** 2)
u0 = lambda X, Y, cx: (X - cx) / Y                      # image coordinate of (X, Y) from a camera at (cx, 0)
flow_true = u0(XS, 1.0, B / 2) - u0(XS, 1.0, -B / 2)
b2 = B / SHRINK
fr = u0(XS, relief(XS), b2 / 2) - u0(XS, relief(XS), -b2 / 2)
theta = float(np.mean(flow_true - fr))                  # small-angle turn adds a near-uniform shift
flow_model = fr + theta
print("(a) sketch: true flow", np.round(flow_true, 3), "| model flow", np.round(flow_model, 3),
      f"| turn {np.degrees(theta):.1f} deg | max difference {np.max(np.abs(flow_model - flow_true)):.3f}")

YA0, HA = 1.98, 1.30                                     # panel (a) bottom and height, inches
WA = (W - 0.30) / 2 - 0.10



def draw_camera(ax, cx, ang, size=0.105, ink=None):
    """A small camera pictogram seen from above: body, lens towards the scene (+y) and a viewfinder bump, rotated by
    ang about the optical centre (cx, 0)."""
    c, s_ = np.cos(ang), np.sin(ang)
    Rm = np.array([[c, s_], [-s_, c]])

    def poly(pts, **kw):
        pts = np.asarray(pts) * size @ Rm + [cx, 0]
        ax.add_patch(matplotlib.patches.Polygon(pts, closed=True, zorder=5, **kw))

    body = [[-0.85, -1.25], [0.85, -1.25], [0.85, -0.35], [-0.85, -0.35]]
    lens = [[-0.42, -0.35], [0.42, -0.35], [0.55, 0.15], [-0.55, 0.15]]
    bump = [[-0.70, -1.25], [-0.25, -1.25], [-0.30, -1.48], [-0.65, -1.48]]
    ink = ink or INK
    poly(bump, facecolor=ink, edgecolor="none")
    poly(body, facecolor=ink, edgecolor="none")
    poly(lens, facecolor="#777777" if ink == INK else "#C8C8C8", edgecolor=ink, lw=0.4)
    dot = np.array([0.45, -0.80]) * size @ Rm + [cx, 0]
    ax.add_patch(matplotlib.patches.Circle(dot, 0.12 * size, color="white", zorder=6))


def sketch(x0, title, surf_x, surf_y, surf_col, cams, flows, path_lab, col_lab, ghost=None):
    ax = fig.add_axes([x0 / W, YA0 / H, WA / W, HA / H])
    ax.set_xlim(-0.75, 0.75)
    ax.set_ylim(-0.62, 1.42)
    ax.axis("off")
    ax.set_aspect("auto")
    # rays from both camera positions to every second sample point
    for (cx, ang) in cams:
        for X in XS[::2]:
            Y = np.interp(X, surf_x, surf_y)
            ax.plot([cx, X], [0, Y], color="#CFCFCF", lw=0.4, zorder=1)
    if ghost is not None:                               # the true flat surface, under the model's relief
        ax.plot(surf_x, ghost, color=C["scene"], lw=0.9, ls=(0, (3, 2)), zorder=2)
        ax.text(-0.73, 1.035, "True surface", ha="left", va="bottom", fontsize=5.4, color=C["scene"])
    ax.plot(surf_x, surf_y, color=surf_col, lw=1.6, solid_capstyle="round", zorder=3)
    for k, (cx, ang) in enumerate(cams):                # camera icons: start pale, end dark; lens towards +y
        draw_camera(ax, cx, ang, ink="#A8A8A8" if k == 0 else INK)
    ax.annotate("", xy=(cams[1][0], -0.21), xytext=(cams[0][0], -0.21),
                arrowprops=dict(arrowstyle="-|>", color=col_lab, lw=0.9, mutation_scale=5, shrinkA=0, shrinkB=0))
    ax.text(0, -0.28, path_lab, ha="center", va="top", fontsize=5.8, color=col_lab)
    # the image motion, drawn as a strip of arrows
    yi = -0.50
    ax.plot([-0.70, 0.70], [yi, yi], color="#E2E2E2", lw=4.5, solid_capstyle="butt", zorder=0)
    for X, fl in zip(XS, flows):
        ax.annotate("", xy=(X + 0.42 * fl, yi), xytext=(X, yi),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=4, shrinkA=0,
                                    shrinkB=0))
    ax.text(0, 1.41, title, ha="center", va="top", fontsize=6.2, color=surf_col, fontweight="bold")
    return ax


xs_ = np.linspace(-0.72, 0.72, 200)
sketch(0.22, "Truth: a flat print", xs_, np.ones_like(xs_), C["scene"],
       [(-B / 2, 0.0), (B / 2, 0.0)], flow_true, "True camera path", INK)
sketch(0.22 + WA + 0.16, "Model: a deep relief", xs_, relief(xs_), C["base"],
       [(-b2 / 2, 0.0), (b2 / 2, -theta)], flow_model, f"Path {SHRINK:.0f}× shorter, turned", C["base"], ghost=np.ones_like(xs_))
xm = 0.22 + WA + 0.08
ym = YA0 + 0.08 * HA + 0.02
# v7 (11 Nov): the label sat left of the strips at 5.4 pt (too small in print); now one line, centred under both strips
fig.text(0.5, (YA0 - 0.045) / H, "Image motion", fontsize=6.0, ha="center", va="top", color=INK)
head(H - 0.03, "(a)", "Why it hides: a deep relief on a short path")
TAG = dict(fontsize=5.6, va="top", ha="left", color="#5B3A8C", fontweight="bold")        # no grey boxes (author, 10 Nov)

import json
from PIL import Image
DD = os.path.join(HERE, "..", "data", "fig3_teddy")
img = np.asarray(Image.open(os.path.join(DD, "print", "00.png")).convert("RGB"))
gt = np.load(os.path.join(DD, "print", "gt_depth.npz"))["depth"][0].astype(float)
vg = np.load(os.path.join(DD, "vggt_print.npz"))["depth_z"][0].astype(float)
st = json.load(open(os.path.join(DD, "stats.json")))
inv = lambda d: (1.0 / d) / np.nanmedian(1.0 / d)       # inverse depth over its median: scale-free, bright = near
ig, iv_ = inv(gt), inv(vg)
vmin, vmax = np.percentile(iv_, [2, 98])
print(f"(a, measured) VGGT inverse depth / median: p2 {vmin:.2f} p98 {vmax:.2f}; true: {np.nanmin(ig):.3f}-{np.nanmax(ig):.3f};"
      f" VGGT path / true path {st['len_vggt']:.3f} ({1 / st['len_vggt']:.1f}x short), direction {st['dir_vggt']:.0f} deg")
cm = plt.get_cmap("Purples_r")                          # purple tones, bright = near (author, 10 Nov)
SZ, GAP, Y0 = 0.86, 0.10, H - 0.24 - 0.86 - 0.12
X0 = (W - 3 * SZ - 2 * GAP) / 2 + 0.05
for k, (im, lab, col) in enumerate(((img, "The print (frame 0)", INK), (ig, "True depth: flat", C["scene"]),
                                    (iv_, "VGGT: a 3D bear", C["base"]))):
    ax = fig.add_axes([(X0 + k * (SZ + GAP)) / W, Y0 / H, SZ / W, SZ / H])
    if im.ndim == 3:
        ax.imshow(im)
    else:
        ax.imshow(im, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(0.5, 1.03, lab, transform=ax.transAxes, ha="center", va="bottom", fontsize=5.8, color=col, fontweight="bold")
fig.text((X0 + 2 * (SZ + GAP) + SZ / 2) / W, (Y0 - 0.05) / H, f"Camera path {1 / st['len_vggt']:.1f}× too short",
         ha="center", va="top", fontsize=5.6, color=C["base"])
fig.text((X0 + SZ + GAP + SZ / 2) / W, (Y0 - 0.05) / H, "Bright = near", ha="center", va="top", fontsize=5.2,
         color=INK)

# ------------------------------------------------------------------ (b) the cameras compensate, across shifts
LV = [0.01, 0.02, 0.04, 0.08, 0.16]
SIX = [m for m in dd.KEYS if m != "dust3r"]          # seven models since v7 (VGGT-Omega added); DUSt3R inflates both twins: stated in the caption
M = {tw: np.array([[R[m, s_, tw][0] for s_ in LV] for m in SIX]) for tw in ("scene", "print")}
ax = axb
xv = np.log2(np.array(LV) / LV[0])
ax.set_yscale("log", base=2)
ax.set_xlim(-0.25, xv[-1] + 0.25)
ax.set_ylim(0.11, 2.6)
ax.grid(True, which="major", color="#E6E6E6", lw=0.5, zorder=0)
ax.axhline(1, color=C["oracle"], lw=0.8, ls=(0, (3, 2)), zorder=1)
STY = {"scene": (C["scene"], "o", "Scene twins"), "print": (C["base"], "s", "Print twins")}
for tw in ("scene", "print"):
    col, mk, lab = STY[tw]
    lo, hi, med = M[tw].min(0), M[tw].max(0), np.median(M[tw], 0)
    ax.fill_between(xv, lo, hi, color=col, alpha=0.18, lw=0, zorder=2)
    ax.plot(xv, med, "-", color=col, lw=1.5, marker=mk, ms=3.6, mec="white", mew=0.5, zorder=4, label=lab)
    print(f"(b) {tw}: median {np.round(med, 2)} | range {np.round(lo, 2)}-{np.round(hi, 2)}")
iv = SIX.index("vggt")
ax.plot(xv, M["print"][iv], "--", color=C["base"], lw=0.8, zorder=3, label="VGGT, print")
ax.set_xticks(xv)
ax.set_xticklabels([f"{x:g}" for x in LV])
ax.set_yticks([0.125, 0.25, 0.5, 1, 2])
ax.set_yticklabels(["⅛", "¼", "½", "1", "2"])
ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel("Camera shift $s$", labelpad=1.5)
ax.set_ylabel("Predicted / true\ncamera translation", labelpad=1.5, linespacing=1.1)
ax.legend(loc="upper center", fontsize=5.8, handlelength=2.2, borderaxespad=0.3, frameon=True, framealpha=0.9,
          edgecolor="#DDDDDD", ncol=3, columnspacing=0.9)
ax.text(-0.2, 0.94, "True length", ha="left", va="top", fontsize=5.6, color=C["oracle"])
gap = np.median(M["scene"], 0) / np.median(M["print"], 0)
ax.annotate("", xy=(xv[2] + 0.12, np.median(M["print"], 0)[2] * 1.08), xytext=(xv[2] + 0.12, np.median(M["scene"], 0)[2] / 1.08),
            arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=0.6, mutation_scale=4))
ax.text(xv[2] + 0.22, np.sqrt(np.median(M["print"], 0)[2] * np.median(M["scene"], 0)[2]),
        f"{gap[2]:.1f}× shorter", ha="left", va="center", fontsize=6, color=INK, fontweight="bold")
head(1.74, "(b)", "They cannot tell: the cameras compensate")

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig3_know_tell_v7.{ext}"), dpi=300)
print("wrote fig3_know_tell_v7", W, H, "font", FONT)
