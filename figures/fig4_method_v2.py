"""Fig. 4 v2 (Sec. 4, full width): RBA-select on one window, shown as three explanations of the measured motion.

Example (7 Nov 2026, author: not the corridor of Fig. 5 nor the bust of Fig. 1): the TUM real-frame print twin
tum-fr1-desk2_0510 at s = 0.08 (an office desk; VGGT reads it as 3D, the frozen rule flattens it with the right plane
twin). Data in ../data/fig4_desk2/ (frames, VGGT outputs, the stored decision fields rba/print_s0.0800.npz).

Panels
  1  frame 0 with the measured motion (RAFT flow 0 -> 3, flowtools.py, torchvision weights);
  2  the three explanations, each fitted with its own cameras, slant and focal (refine_ba.solve with lam fixed to 1, 0,
     -1, Huber 1 px, the paper's priors, started from VGGT's cameras): dots on frame 0 coloured by how far each point
     lands from where the flow says it went in frame 3 (px). The fits are recomputed here on this one window with the
     Mac's RAFT, so they illustrate the idea; the decision numbers in panel 3 are the stored ones (rba_hyp, rba_regions,
     rba_gate) from the paper's run.
  3  the decision checks and the output.
Run: python fig4_method_v2.py -> ../fig4_method_v2.pdf/.png
"""
import os
import sys

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "pilot", "src"))
import figcommon as fc  # noqa: E402
import figstyle  # noqa: E402
import flowtools  # noqa: E402

figstyle.setup()
plt.rcParams["savefig.bbox"] = "standard"
C = figstyle.C
D = os.path.join(HERE, "..", "data", "fig4_desk2")
OUT = os.path.join(HERE, "..")
GLYPH = ["Arial", "Arial Unicode MS", "DejaVu Sans"]

# ------------------------------------------------------------------ data and the three fits
z = dict(np.load(os.path.join(D, "vggt_print.npz"), allow_pickle=True))
ims = [fc.to_uint8(plt.imread(os.path.join(D, "print", f"0{k}.png"))) for k in range(4)]
stored = dict(np.load(os.path.join(D, "rba", "print_s0.0800.npz"), allow_pickle=True))
LR0, LRm1 = float(stored["rba_hyp"][5]), float(stored["rba_hyp"][6])
rg = stored["rba_regions"]
gains_ok = rg[rg[:, 1] >= 100, 0]
assert bool(stored["rba_gate"]) and LR0 > 5000 and LR0 >= LRm1 and np.all(gains_ok < 0.3), "stored fields: not flattened"

cache = os.path.join(D, "fits_local.npz")
if os.path.exists(cache):
    F = dict(np.load(cache))
else:
    import refine_ba as rb
    import refine_ra as rr
    from refine_mc import quat_to_R
    D0, f0, c, U, V, rho0, pc = rb.frame0_grid(z)
    rng = np.random.default_rng(0)
    data, pts = [], []
    for k in range(1, 4):
        fl = flowtools.raft_flow(ims[0], ims[k], "fig4_desk2_print", k)
        bk = flowtools.raft_flow(ims[k], ims[0], "fig4_desk2_print_back", k)
        h, w = fl.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        q = np.stack([xx + fl[..., 0], yy + fl[..., 1]], -1)
        qi = np.clip(np.round(q).astype(int), 0, [w - 1, h - 1])
        fb = np.linalg.norm(fl + bk[qi[..., 1], qi[..., 0]], axis=-1) < 1 + 0.05 * np.linalg.norm(fl, axis=-1)
        ok = fb & (q[..., 0] >= 0) & (q[..., 0] < w) & (q[..., 1] >= 0) & (q[..., 1] < h)
        p0 = rr.textured_sample(ims[0], ok)
        if len(p0) > 1500:
            p0 = p0[rng.choice(len(p0), 1500, replace=False)]
        xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
        qq = p0 + fl[yi, xi].astype(np.float64)
        u, v = U[yi, xi], V[yi, xi]
        data.append((u, v, rho0[yi, xi], pc[0] * u + pc[1] * v + pc[2], qq, f0, c))
        pts.append(p0)
    Rm = [quat_to_R(qq) for qq in z["cam_quats"].astype(np.float64)]
    cam_model = []
    for k in range(1, 4):
        Rk = Rm[k].T @ Rm[0]
        tk = Rm[k].T @ (z["cam_trans"][0] - z["cam_trans"][k])
        cam_model.append(np.r_[cv2.Rodrigues(Rk)[0].ravel(), tk])
    pri = {"lam_sd": 0.5, "fs_sd": 0.1, "w": 1.0}
    F = {"p3": pts[2]}
    for h in (1.0, 0.0, -1.0):
        r = rb.solve(data, 3, np.r_[h, 0, 0, 0, np.concatenate(cam_model)], pri, max_nfev=200, lam_fix=h)
        cost, res = rb.data_cost(r.x, data, 3)
        n = [len(d[4]) for d in data]
        i = 2 * (n[0] + n[1])
        F[f"r{h:+.0f}"] = np.stack([res[i:i + n[2]], res[i + n[2]:i + 2 * n[2]]], 1)
        F[f"c{h:+.0f}"] = np.array(cost)
    np.savez_compressed(cache, **F)
MIS = {h: np.linalg.norm(F[f"r{h:+.0f}"], axis=1) for h in (1, 0, -1)}
for h in (1, 0, -1):
    print(f"lambda {h:+d}: median mismatch {np.median(MIS[h]):.2f} px, p90 {np.percentile(MIS[h], 90):.2f} px, "
          f"robust cost {float(F[f'c{h:+.0f}']):.0f}")
print(f"stored: deviance D0 {LR0:.0f}, D-1 {LRm1:.0f}, max regional gain {gains_ok.max():.2f}")

# ------------------------------------------------------------------ layout (inches)
W = figstyle.TEXT_W
T = 1.12                  # tile side
HEAD = 0.20               # stage headers
SUB = 0.15                # tile titles
BOT = 0.34                # text under the tiles
H = BOT + T + SUB + HEAD + 0.02
yT = BOT
xA = 0.03
xB = xA + T + 0.22
xs = [xB + i * (T + 0.07) for i in range(3)]
xCB = xs[2] + T + 0.05
xE = xCB + 0.36
WE = W - xE - 0.02
fig = plt.figure(figsize=(W, H))


def axes(x, y, w, h, frame=True):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(frame); s_.set_linewidth(0.4); s_.set_color(C["ink"])
    return ax


def text(x, y, s, size=6.3, color=None, ha="center", va="baseline", **kw):
    return fig.text(x / W, y / H, s, ha=ha, va=va, fontsize=size, color=color or C["ink"], **kw)


yH = yT + T + SUB + 0.06
text(xA + T / 2, yH, "1. Measure the motion", 7, fontweight="bold")
text((xs[0] + xs[2] + T) / 2, yH, "2. Three explanations, each with its own cameras", 7, fontweight="bold")

# 1: frame 0 with the measured flow 0 -> 3
fl3 = flowtools.raft_flow(ims[0], ims[3], "fig4_desk2_print", 3)
ax = axes(xA, yT, T, T)
ax.imshow(ims[0], interpolation="lanczos")
st = 58
yy, xx = np.mgrid[st // 2:518:st, st // 2:518:st]
f_ = fl3[yy, xx].reshape(-1, 2)
ax.quiver(xx.ravel(), yy.ravel(), f_[:, 0], -f_[:, 1], color=C["classical"], angles="xy", scale_units="xy", scale=1.0,
          width=0.014, headwidth=3.0, headlength=3.4, headaxislength=3.0, edgecolor="white", linewidth=0.3)
ax.set_xlim(-0.5, 517.5); ax.set_ylim(517.5, -0.5)
text(xA + T / 2, yT + T + 0.035, "Print twin, frame 0", 6.3)
text(xA + T / 2, yT - 0.05, "Measured flow", 6.0, va="top")
fig.patches.append(matplotlib.patches.FancyArrowPatch(((xA + T + 0.03) / W, (yT + T / 2) / H), ((xB - 0.03) / W, (yT + T / 2) / H),
                                                      transform=fig.transFigure, arrowstyle="-|>,head_length=3,head_width=1.8",
                                                      lw=0.8, color=C["ink"]))

# 2: mismatch of each explanation
cmap = LinearSegmentedColormap.from_list("mis", ["#F7F7F7", "#F2B48F", C["base"], "#5A1E0E"])
dim = (0.45 * ims[0] / 255.0 + 0.55)
p3 = F["p3"]
HYP = [(1, "Model's relief", r"$\lambda=1$", C["base"]), (0, "A plane", r"$\lambda=0$", C["ours"]),
       (-1, "Flipped relief", r"$\lambda=-1$", C["flipped"])]
for x_, (h, name, lab, col) in zip(xs, HYP):
    ax = axes(x_, yT, T, T)
    ax.imshow(dim, interpolation="lanczos")
    o = np.argsort(MIS[h])
    ax.scatter(p3[o, 0], p3[o, 1], c=np.clip(MIS[h][o], 0, 2), cmap=cmap, vmin=0, vmax=2, s=3.2, linewidths=0)
    ax.set_xlim(-0.5, 517.5); ax.set_ylim(517.5, -0.5)
    for s_ in ax.spines.values():
        s_.set_color(col); s_.set_linewidth(1.2 if h == 0 else 0.6)
    text(x_ + T / 2, yT + T + 0.035, f"{name}  {lab}", 6.5, color=col, fontweight="bold" if h == 0 else "normal")
    text(x_ + T / 2, yT - 0.05, f"Median mismatch {np.median(MIS[h]):.2f} px", 6.0, va="top",
         color=col if h == 0 else C["ink"], fontweight="bold" if h == 0 else "normal")
cax = axes(xCB, yT + 0.12, 0.06, T - 0.24)
cb = plt.colorbar(matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 2), cmap=cmap), cax=cax)
cb.set_ticks([0, 1, 2]); cb.set_ticklabels(["0", "1", "≥2 px"]); cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
cb.outline.set_linewidth(0.4)

# 3: the decision as a flowchart (decision diamonds, yes down, no right to the terminal "keep");
#    the values are the stored fields of the paper's run
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402
axD = fig.add_axes([xE / W, 0, (W - xE) / W, 1]); axD.set_xlim(xE, W); axD.set_ylim(0, H); axD.axis("off")
DECS = [("Translation?", "Gate open"),
        (r"$\mathcal{D}_0>\tau$?", f"{LR0 / 1000:,.0f}k > 5k"),
        (r"$\mathcal{D}_0\geq\mathcal{D}_{-1}$?", f"{LR0 / 1000:,.0f}k ≥ {LRm1 / 1000:,.0f}k"),
        (r"All $\lambda_r<0.3$?", f"Max {gains_ok.max():.2f}")]
dw, dh, dgap = 0.98, 0.235, 0.075
cx = xE + 0.02 + dw / 2
text(cx, yH, "3. Decide", 7, fontweight="bold")   # centred on the decision chain
y_ = yT + T + SUB - 0.01
cys = []
arrow = dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", lw=0.6, color=C["ink"], shrinkA=0, shrinkB=0)
for k, (q, val) in enumerate(DECS):
    cy = y_ - dh / 2
    axD.add_patch(Polygon([[cx, cy + dh / 2], [cx + dw / 2, cy], [cx, cy - dh / 2], [cx - dw / 2, cy]], closed=True,
                          fc="#F2F2F2", ec="#888888", lw=0.6))
    axD.text(cx, cy + 0.028, q, fontsize=5.7, ha="center", va="center", color=C["ink"])
    axD.text(cx, cy - 0.042, val, fontsize=4.7, ha="center", va="center", color="#666666")
    cys.append(cy)
    y_ -= dh + dgap
# yes: down the chain
for k in range(len(cys) - 1):
    axD.annotate("", xy=(cx, cys[k + 1] + dh / 2), xytext=(cx, cys[k] - dh / 2), arrowprops=arrow)
    axD.text(cx + 0.03, (cys[k] - dh / 2 + cys[k + 1] + dh / 2) / 2, "Yes", fontsize=5.0, color="#555555",
             ha="left", va="center")
# yes at the end: flatten (terminal)
yo_top = cys[-1] - dh / 2 - dgap
axD.annotate("", xy=(cx, yo_top), xytext=(cx, cys[-1] - dh / 2), arrowprops=arrow)
axD.text(cx + 0.03, yo_top + dgap / 2, "Yes", fontsize=5.0, color="#555555", ha="left", va="center")
oh = 0.24
axD.add_patch(FancyBboxPatch((cx - dw / 2, yo_top - oh), dw, oh, boxstyle="round,pad=0,rounding_size=0.06",
                             fc="white", ec="#888888", lw=0.6))
axD.text(cx, yo_top - oh / 2, "Flatten: flat depth,\nrepaired cameras", fontsize=5.8, color=C["ink"], ha="center",
         va="center", linespacing=1.05)
# no: to the right, into one terminal
kx0 = cx + dw / 2 + 0.13
kw = W - 0.02 - kx0
ky0, ky1 = cys[2] - 0.06, cys[1] + 0.06
axD.add_patch(FancyBboxPatch((kx0, ky0), kw, ky1 - ky0, boxstyle="round,pad=0,rounding_size=0.06",
                             fc="white", ec="#888888", lw=0.6))
axD.text(kx0 + kw / 2, (ky0 + ky1) / 2, "Keep the\nmodel's\noutput", fontsize=5.6, color=C["ink"], ha="center",
         va="center", linespacing=1.1)
xbus = kx0 - 0.06
for cy in cys:
    axD.plot([cx + dw / 2, xbus], [cy, cy], color="#888888", lw=0.6)
axD.plot([xbus, xbus], [cys[-1], cys[0]], color="#888888", lw=0.6)
axD.annotate("", xy=(kx0, (ky0 + ky1) / 2), xytext=(xbus, (ky0 + ky1) / 2), arrowprops=dict(arrow, color="#888888"))
for cy in cys:
    axD.text(xbus - 0.012, cy + 0.015, "No", fontsize=4.6, color="#777777", ha="right", va="bottom")   # 12 Nov: a gap before the line (author)
axD.text(-1, -1, "", fontsize=5.0, color="#555555", ha="center", va="bottom")

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig4_method_v2.{ext}"), dpi=300)
print("wrote fig4_method_v2.pdf/png", W, round(H, 2))
