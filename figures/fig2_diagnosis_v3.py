"""Fig. 2 v2 (Sec. 3.2, full width): the evidence diverges, the outputs do not.

Redesign of fig2_diagnosis.py (7 Nov 2026). One message per panel:
(a) One ETH3D twin pair (eth-largeloop1_0569, two helmets; same example as v1) at s = 0.02, 0.04, 0.08, 0.16.
    Rows 1-2: measured parallax of the scene and the print twin = |RAFT flow 0 -> 3 minus the best homography|
    (LMedS fit, plane_residual below), on one colour scale in pixels. The scene's parallax grows with s; the
    print's stays near zero. Row 3: VGGT's frame-0 inverse depth for the print twin (saved outputs), one colour scale;
    the label in each tile is the print's relief over the scene twin's relief at the same s (fc.relief_value).
    Column 0: frame 0 of each twin (identical up to the re-noising step) and the truth for the print (flat).
    s = 0.32 is left out: there RAFT's own errors on the print (p90 ~ 20 px) would look like parallax.
    The flows are an illustration (torchvision RAFT, flowtools.py); no number in the paper is read from them.
(b) Arrow chart (diag_data.load_a, same data as v1's right panel): for each model, P(3D) of the real-frame print twins
    at s = 0 (open circle) and at s = 0.32 (arrowhead). Bands: the classical statistic on prints (6-13 %, s >= 0.01)
    and on scenes (91-100 %, diag_data's grey note). Replaced the line plot on 7 Nov (author: too small, unclear).
    A d' = 1 gap chart (rendered twins) was tried as a middle panel and dropped on 7 Nov: it duplicated Tab. 1.
Run: python fig2_diagnosis_v2.py -> ../fig2_diagnosis_v2.pdf/.png; prints every plotted number.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_data as dd  # noqa: E402
import figcommon as fc  # noqa: E402
import figstyle  # noqa: E402
import flowtools  # noqa: E402

# ---- Eight models (11 Nov 2026): VGGT-Omega added after VGGT (Table 1 order). The shared module is patched here so
# that the older figure scripts, which use seven models, keep working unchanged.
dd.KEYS = ['vggt', 'vggt_omega', 'pi3', 'pi3x', 'mapanything', 'da3', 'cut3r', 'dust3r']
dd.NAMES['vggt_omega'] = 'VGGT-\u03a9'
dd.MARK['vggt_omega'] = '*'
dd.SHADE = {k: dd.mix(dd.C['base'], '#000000', 0.5 * (1 - i / 7)) for i, k in enumerate(dd.KEYS)}

figstyle.setup()
# Arial on the authors' Mac; Liberation Sans (metric-compatible) where Arial is missing
FONT = "Arial" if any(f.name == "Arial" for f in font_manager.fontManager.ttflist) else "Liberation Sans"
plt.rcParams.update({"font.family": FONT, "savefig.bbox": "standard", "mathtext.fontset": "custom",
                     "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold"})
C, INK = figstyle.C, figstyle.C["ink"]
EX = os.path.join(HERE, "..", "data", "example_eth_helmets")
OUT = os.path.join(HERE, "..")
SHOW = [0.02, 0.04, 0.08, 0.16]
PAR_MAX = 8.0                       # px, top of the parallax colour scale (scene values above it saturate)


# ------------------------------------------------------------------ (a) data
def frames_of(twin, s):
    d = os.path.join(EX, "frames", f"{twin}_s{s:.4f}")
    return [fc.to_uint8(plt.imread(os.path.join(d, f"0{k}.png"))) for k in range(4)]


def parallax_map(twin, s):
    fr = frames_of(twin, s)
    fl = flowtools.raft_flow(fr[0], fr[3], f"helmets_{twin}_s{s:.4f}", 3)
    return fr, plane_residual(fl)


def plane_residual(fl, step=4):
    """|flow - best homography| per pixel. The homography is fitted by least median of squares on a 4-px grid:
    RANSAC (flowtools.homography_residual) locks onto a different plane at each s (table, helmet, background), which
    made the maps of neighbouring shifts look unrelated; LMedS keeps the table plane at every s."""
    import cv2
    h, w = fl.shape[:2]
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    p = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    Hm, _ = cv2.findHomography(p, p + fl[yy, xx].reshape(-1, 2), cv2.LMEDS)
    yy, xx = np.mgrid[0:h, 0:w]
    P = np.c_[xx.ravel(), yy.ravel()].astype(np.float32)
    r = P + fl.reshape(-1, 2) - cv2.perspectiveTransform(P[None], Hm)[0]
    return np.hypot(r[:, 0], r[:, 1]).reshape(h, w)


def depth0(twin, s):
    return fc.npz(os.path.join(EX, "vggt", f"{twin}_s{s:.4f}.npz"))["depth_z"][0].astype(np.float64)


cols = []
for s in SHOW:
    fr_sc, par_sc = parallax_map("scene", s)
    fr_pr, par_pr = parallax_map("print", s)
    Dp, Ds = depth0("print", s), depth0("scene", s)
    rho = fc.inv_for_display(1 / np.maximum(Dp, 1e-6))
    cols.append(dict(s=s, par_sc=par_sc, par_pr=par_pr, rho=rho / np.nanmedian(rho),
                     rel_pr=fc.relief_value(Dp), rel_sc=fc.relief_value(Ds),
                     f0_sc=fr_sc[0], f0_pr=fr_pr[0]))
allrho = np.concatenate([c["rho"][np.isfinite(c["rho"])] for c in cols])
vmin, vmax = np.nanpercentile(allrho, [2, 98])
print("(a) s =", SHOW)
print("  scene parallax median / p90 px:", [(round(np.nanmedian(c["par_sc"]), 2), round(np.nanpercentile(c["par_sc"], 90), 1)) for c in cols])
print("  print parallax median / p90 px:", [(round(np.nanmedian(c["par_pr"]), 2), round(np.nanpercentile(c["par_pr"], 90), 2)) for c in cols])
print("  VGGT relief print / scene     :", [(round(c["rel_pr"], 3), round(c["rel_sc"], 3), round(c["rel_pr"] / c["rel_sc"], 2)) for c in cols])

# ------------------------------------------------------------------ layout (inches)
W = figstyle.TEXT_W
T, G, RG = 0.52, 0.03, 0.035          # tile, column gap, row gap
X0 = 0.60                              # left edge of column 0 (row labels to its left)
XC1 = X0 + T + 0.09                    # first s column
Y_BOT, Y_TOP = 0.27, 0.36
H = Y_BOT + 3 * T + 2 * RG + Y_TOP
ys = [Y_BOT + 2 * (T + RG), Y_BOT + (T + RG), Y_BOT]       # rows top -> bottom
xs = [XC1 + i * (T + G) for i in range(len(SHOW))]
x_cb = xs[-1] + T + 0.05
fig = plt.figure(figsize=(W, H))


def axes(x, y, w, h, frame=True):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(frame); sp.set_linewidth(0.4); sp.set_color(INK)
    return ax


def text(x, y, s, size=6.5, color=None, ha="center", va="baseline", **kw):
    return fig.text(x / W, y / H, s, ha=ha, va=va, fontsize=size, color=color or INK, **kw)


par_cmap = LinearSegmentedColormap.from_list("par", ["#FFFFFF", "#F3E3C0", C["classical"], "#3A2808"])
par_cmap.set_bad("#BBBBBB")
dcm = plt.get_cmap(figstyle.DEPTH_CMAP).copy()
dcm.set_bad("#BBBBBB")

# column 0: frame 0 of both twins, and the truth for the print
for y, img in [(ys[0], cols[0]["f0_sc"]), (ys[1], cols[0]["f0_pr"])]:
    axes(X0, y, T, T).imshow(img, interpolation="lanczos")
ax = axes(X0, ys[2], T, T)
ax.imshow(np.full((8, 8), np.nanmedian(allrho)), cmap=dcm, vmin=vmin, vmax=vmax)
ax.text(0.5, 0.5, "Flat", transform=ax.transAxes, ha="center", va="center", fontsize=6.5, color="white", fontweight="bold")
text(X0 + T / 2, ys[0] + T + 0.04, "Frame 0", 6.5)
text(X0 + T / 2, Y_BOT - 0.05, "Truth", 6.0, va="top")

# the four shifts
for x, c in zip(xs, cols):
    for y, key in [(ys[0], "par_sc"), (ys[1], "par_pr")]:
        im_par = axes(x, y, T, T).imshow(c[key], cmap=par_cmap, norm=PowerNorm(0.5, 0, PAR_MAX), interpolation="nearest")
    ax = axes(x, ys[2], T, T)
    ax.imshow(c["rho"], cmap=dcm, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.text(0.5, 0.05, f"{100 * c['rel_pr'] / c['rel_sc']:.0f}%", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=6, color="white", fontweight="bold")
    text(x + T / 2, ys[0] + T + 0.04, f"$s$ = {c['s']:g}", 6.5)
# the camera travels further: an arrow over the four shift columns
ya = ys[0] + T + 0.19
fig.add_artist(matplotlib.patches.FancyArrowPatch(((xs[0] + 0.02) / W, ya / H), ((xs[-1] + T - 0.02) / W, ya / H),
               transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6, lw=0.6, color=INK))
text((xs[0] + xs[-1] + T) / 2, ya + 0.035, "The camera travels further", 6.2, style="italic")
# parallax colour bar, next to rows 1-2
cax = fig.add_axes([x_cb / W, ys[1] / H, 0.045 / W, (2 * T + RG) / H])
cb = fig.colorbar(im_par, cax=cax, extend="max", ticks=[0, 1, 4, 8])
cb.outline.set_linewidth(0.4)
cb.ax.tick_params(labelsize=5.5, width=0.4, length=1.5, pad=1)
cb.set_label("Parallax (px)", fontsize=5.6, labelpad=1)
# row labels
lab = dict(ha="right", va="center", linespacing=1.1, size=6.2)
text(X0 - 0.05, ys[0] + T / 2, "Scene twin:\nparallax", color=C["scene"], **lab)
text(X0 - 0.05, ys[1] + T / 2, "Print twin:\nparallax", color=C["scene"], **lab)
text(X0 - 0.05, ys[2] + T / 2, "Print twin:\nVGGT depth", color=C["base"], fontweight="bold", **lab)
text((xs[0] + xs[-1] + T) / 2, Y_BOT - 0.05, "Relief, % of the scene twin's",
     6.0, va="top")
fig.text(0.004, (H - 0.04) / H, "(a)", fontsize=7, fontweight="bold", va="top", color=INK)

# ------------------------------------------------------------------ (b) paired bars: no motion vs camera moved far
# 12 Nov 2026 (author: the slope chart was hard to read; asked for bars that show the change, after a GenVidBench-style
# panel). Per model: light bar = share of real-frame print twins read as 3D at s = 0, dark bar = the same at s = 0.32.
# The part of the light bar above the dark bar is hatched: that is the drop. The ochre band is what the parallax says:
# the classical statistic reads only 6-13 % of the prints as 3D (s >= 0.01). A model that used the parallax would
# drop its dark bar into the band. Old slope chart: drafts/fig2_diagnosis_v3_before_bars.py
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

A = dd.load_a()
P = {m: 100 * A["pooled"][m] for m in dd.KEYS}
cl = 100 * A["classical"][1:]                       # classical statistic on prints, s >= 0.01
order = sorted(dd.KEYS, key=lambda m: -P[m][-1])    # highest at s = 0.32 first
XC0 = 4.47                                          # left edge of the axis (inches)
AXB, AXT = 0.40, H - 0.50                           # axis bottom / top (inches)
axc = fig.add_axes([XC0 / W, AXB / H, (W - XC0 - 0.02) / W, (AXT - AXB) / H])
n = len(order)
BW = 0.40                                            # bar width (one model = 1 unit)
axc.set_xlim(-0.55, n - 0.45)
axc.set_ylim(0, 100)
for sp in ("top", "right"):
    axc.spines[sp].set_visible(False)
axc.spines["left"].set_linewidth(0.5); axc.spines["bottom"].set_linewidth(0.5)
axc.set_yticks([0, 25, 50, 75, 100]); axc.tick_params(axis="y", labelsize=5.6, length=2, width=0.4, pad=1)
axc.set_ylabel("Prints read as 3D (%)", fontsize=6.0, labelpad=1.5)
for yv in (25, 50, 75, 100):
    axc.axhline(yv, color="#EDEDED", lw=0.5, zorder=0)
# Colours from panel (a) (author, 12 Nov): bars in the teal of the depth colour map (viridis 0.5, the "Flat" tile),
# VGGT in its orange. The parallax line was ochre (the parallax colour bar) until the author asked for black.
MOD_D = matplotlib.colors.to_hex(plt.get_cmap(figstyle.DEPTH_CMAP)(0.5))
GREY_L, GREY_D = dd.mix(MOD_D, "#FFFFFF", 0.62), MOD_D
PAR_C = INK                                          # author, 12 Nov: the parallax line in black, not ochre
HL_L, HL_D = dd.mix(C["base"], "#FFFFFF", 0.55), C["base"]
plt.rcParams["hatch.linewidth"] = 0.45
for i, m in enumerate(order):
    a_, b_ = P[m][0], P[m][-1]
    hl = m == "vggt"
    cl_, cd_ = (HL_L, HL_D) if hl else (GREY_L, GREY_D)
    xl, xr = i - BW / 2 - 0.01, i + BW / 2 + 0.01
    # light bar: solid up to the dark bar's height, hatched above it (the drop)
    axc.bar(xl, b_, BW, color=cl_, lw=0, zorder=2)
    axc.bar(xl, a_ - b_, BW, bottom=b_, facecolor=dd.mix(cl_, "#FFFFFF", 0.5), edgecolor=cd_, lw=0,
            hatch="//////", zorder=2)
    axc.add_patch(Rectangle((xl - BW / 2, b_), BW, a_ - b_, fill=False, ec=cd_, lw=0.5, ls=(0, (2, 1)), zorder=3))
    axc.bar(xr, b_, BW, color=cd_, lw=0, zorder=2)
    tc = HL_D if hl else "#444444"
    fw = "bold" if hl else "normal"
    axc.text(xl, a_ + 1.2, f"{a_:.0f}", ha="center", va="bottom", fontsize=5.3, color=tc, fontweight=fw)
    axc.text(xr, b_ + 1.2, f"{b_:.0f}", ha="center", va="bottom", fontsize=5.3, color=tc, fontweight=fw)
# what the parallax says at s = 0.32: the classical statistic on prints, a thin dashed line over the bars
# (author, 12 Nov: the 6-13 % band was too heavy). A model that used the parallax would drop its dark bar to it.
axc.axhline(cl[-1], color=PAR_C, lw=0.9, ls=(0, (3, 1.5)), zorder=5)
# model names under the bars
axc.set_xticks(range(n))
axc.set_xticklabels([dd.NAMES[m] for m in order], rotation=30, ha="right", rotation_mode="anchor", fontsize=5.8)
axc.tick_params(axis="x", length=0, pad=2)
for lab_, m in zip(axc.get_xticklabels(), order):
    if m == "vggt":
        lab_.set_color(HL_D); lab_.set_fontweight("bold")
# legend under the title
hand = [Patch(fc=GREY_L, lw=0, label="No motion"),
        Patch(fc=GREY_D, lw=0, label="Camera moved far ($s$ = 0.32)"),
        Patch(fc=dd.mix(GREY_L, "#FFFFFF", 0.5), ec=GREY_D, hatch="//////", lw=0.5, ls=(0, (2, 1)), label="Drop"),
        Line2D([], [], color=PAR_C, lw=0.9, ls=(0, (3, 1.5)), label=f"What the parallax says ({cl[-1]:.0f}%)")]
fig.legend(handles=hand, loc="upper left", bbox_to_anchor=((XC0 - 0.28) / W, (H - 0.16) / H), ncol=2, fontsize=5.6,
           handlelength=1.3, handleheight=0.9, handletextpad=0.4, columnspacing=0.9, labelspacing=0.3,
           borderaxespad=0, frameon=False)
fig.text((XC0 - 0.42) / W, (H - 0.04) / H, "(b)", fontsize=7, fontweight="bold", va="top", color=INK)
fig.text((XC0 - 0.18) / W, (H - 0.04) / H, "Even when the camera moves far, prints stay 3D", fontsize=6.5, va="top",
         color=INK)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig2_diagnosis_v3.{ext}"), dpi=300)
print("wrote fig2_diagnosis_v3", W, round(H, 2), "font", FONT)
print("(b) % prints read as 3D, pooled, s = 0 -> 0.32:")
for m in order:
    print(f"  {dd.NAMES[m]:12s} {P[m][0]:5.1f} -> {P[m][-1]:5.1f}")
print("  classical on prints, s >= 0.01:", np.round(cl, 1))
