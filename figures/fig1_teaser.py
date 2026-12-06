"""Fig. 1 (page 1, full width): parallax blindness and its cure on one real-frame twin.

Example (5 Nov, author's choice): the ETH3D real-frame twin eth-einsteingloballightchanges1_0691 at s = 0.08.
Rule: among the 766 TUM / ETH3D prints at s = 0.08 that VGGT reads as 3D (q > 0.5) and the frozen rule flattens with
the right plane twin (F8b rows), with little camera rotation (<= 6 deg) and a scene twin of clear relief (GT relief
>= 0.1; 160 items), the one whose true image shift (GT depth and cameras, frame 0 -> 3) differs most between near and
far points (median shift of the nearest 15 % over the farthest 15 %: 7.5x; the previous example tum-fr2-desk_1506 had
1.7x) while pointing the same way (>= 90 % of points). Data in ../data/fig1_einstein/ (frames, GT depth and cameras,
VGGT's outputs for both twins, the decision-free RBA fields rba_sel4_raw of both twins, the full-sequence flat output
with plane twins f8b/ood_full; copied read-only from Big Red scratch / project on 5 Nov). The previous version is
old/fig1_teaser_desk.py with ../old/fig1_teaser_desk.pdf.

Rows: the real scene twin (real frames) and the print twin (frame 0 warped as a flat picture along the same cameras).
Columns:
  frame 0                 identical in both twins (pixel for pixel, up to the re-noising step);
  after the camera moves  frame 3 with RAFT flow 0 -> 3 (flowtools.py) drawn to scale on a coarse grid: in the scene
                          near points shift more, on the print every point shifts alike;
  VGGT                    frame-0 inverse depth of VGGT: the same relief for both twins;
  RBA-select              the output of the rule: the scene twin unchanged, the print twin flattened (lowest-cost
                          plane twin, here the stored candidate itself);
  in 3D                   the print twin in 3D (12 Nov, author: cameras into the 3D space, no corner thumbnail): frame 0
                          of the print as a texture on its true plane, VGGT's frame-0 points of the print (Lambert-shaded,
                          one point per pixel), the outline of our flat output, and the four camera frustums (true,
                          VGGT's, ours), with the cameras magnified in an inset of the same view. The previous top-view
                          version is old/fig1_teaser_topview.py with ../old/fig1_teaser_topview.pdf.
Numbers (in the caption since 12 Nov, printed by the script): direction error and path length ratio of VGGT's and
our cameras on the print twin (stats.json).
Run: python fig1_teaser.py  -> ../fig1_teaser.pdf / .png
"""
import json
import os
import sys

import matplotlib
import matplotlib.collections
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
TAG = "fig1_eth-einsteingloballightchanges1_0691"   # RAFT cache tag in ../data/flow_cache
sys.path.insert(0, HERE)
import figcommon as fc  # noqa: E402
import figstyle  # noqa: E402
import flowtools  # noqa: E402

figstyle.setup()
plt.rcParams["savefig.bbox"] = "standard"
C = figstyle.C
D = os.path.join(HERE, "..", "data", "fig1_einstein")
RBA = os.path.join(D, "rba")
OUT = os.path.join(HERE, "..")
GLYPH = ["Arial", "Arial Unicode MS", "DejaVu Sans"]

# ------------------------------------------------------------------ data
meta_p = fc.meta(os.path.join(D, "print", "meta.json"))
zmed, fgt = meta_p["z_med"], meta_p["K"][0][0]
Cgt = fc.gt_centres(meta_p)
zs, zp = fc.npz(os.path.join(D, "vggt_scene.npz")), fc.npz(os.path.join(D, "vggt_print.npz"))
out = fc.npz(os.path.join(D, "rba_flat_print.npz"))
rb_s, rb_p = fc.npz(os.path.join(RBA, "scene_s0.0800.npz")), fc.npz(os.path.join(RBA, "print_s0.0800.npz"))
assert np.array_equal(rb_p["depth_z"][0], zp["depth_z"][0]) and np.array_equal(rb_s["depth_z"][0], zs["depth_z"][0])
# the rule's decisions, recomputed from the stored fields (rule region:5000:0.3): flat iff gate and LR0 > 5000 and
# LR0 >= LR-1 and every region with >= 100 points has gain < 0.3
def decision(z):
    h, rg = z["rba_hyp"], z["rba_regions"]
    ok = rg[:, 1] >= 100
    return bool(z["rba_gate"]) and h[5] > 5000 and h[5] >= h[6] and np.all(rg[ok, 0] < 0.3)
assert decision(rb_p) and not decision(rb_s), "stored fields do not give flatten / keep"
print("print: LR0 %.0f LR-1 %.0f gains %s" % (rb_p["rba_hyp"][5], rb_p["rba_hyp"][6], np.round(rb_p["rba_regions"][:, 0], 2)))
print("scene: LR0 %.0f LR-1 %.0f gains %s" % (rb_s["rba_hyp"][5], rb_s["rba_hyp"][6], np.round(rb_s["rba_regions"][:, 0], 2)))

frames = {tw: [fc.to_uint8(plt.imread(os.path.join(D, tw, f"0{k}.png"))) for k in range(4)] for tw in ("scene", "print")}
# frame 0 is the same image in both twins up to the re-noising step (fresh noise, sigma 2/255, seeded per sequence)
d0 = np.abs(frames["scene"][0].astype(int) - frames["print"][0].astype(int))
assert d0.max() <= 16 and d0.mean() < 3, "frame 0 differs between the twins by more than the re-noising"
print(f"frame 0, scene vs print twin: max |diff| {d0.max()} levels, mean {d0.mean():.2f} (the re-noising step)")

# inverse depth of VGGT (both twins) and of the flattened print (selected plane twin)
D0s, D0p = zs["depth_z"][0].astype(np.float64), zp["depth_z"][0].astype(np.float64)
sel, rho_flat, Cr, f_sel = fc.selected_twin(zp, out)
rho_s, rho_p, rho_f = (fc.inv_for_display(1 / np.maximum(D0s, 1e-6)), fc.inv_for_display(1 / np.maximum(D0p, 1e-6)),
                       fc.inv_for_display(rho_flat))
# one colour scale for the whole figure: VGGT's maps (both twins) and the flat output, scaled to the same median
med = np.nanmedian(rho_s)
rho_p = rho_p * med / np.nanmedian(rho_p)
rho_f = rho_f * med / np.nanmedian(rho_f)
vmin, vmax = np.nanpercentile(np.concatenate([rho_s[np.isfinite(rho_s)], rho_p[np.isfinite(rho_p)]]), [2, 98])

# arrows: RAFT flow 0 -> 3 (the image shift of each point), to scale, on a coarse grid; points whose shift leaves the
# frame are left out
PAR = {}
for tw in ("scene", "print"):
    fl = flowtools.raft_flow(frames[tw][0], frames[tw][3], f"{TAG}_{tw}", 3)
    st = 74
    yy, xx = np.mgrid[st // 2:fl.shape[0]:st, st // 2:fl.shape[1]:st]
    p_ = np.c_[xx.ravel(), yy.ravel()].astype(float)
    f_ = fl[yy, xx].reshape(-1, 2).astype(float)
    hd = p_ + f_
    ok = (hd[:, 0] > 4) & (hd[:, 0] < fl.shape[1] - 4) & (hd[:, 1] > 4) & (hd[:, 1] < fl.shape[0] - 4)
    PAR[tw] = (p_[ok], f_[ok])
    r = np.hypot(*f_[ok].T)
    print(f"{tw}: image shift 0 -> 3, median {np.median(r):.1f} px, p10-p90 {np.percentile(r, 10):.1f}-{np.percentile(r, 90):.1f} px")

# cameras from above (frame-0 coordinates), each output scaled to the true median depth
f0 = float(zp["focal_px"][0]) * D0p.shape[1] / float(zp["res"])
sc_v = zmed / np.median(D0p)
Cv = fc.model_centres(zp, sc_v)
sc_r = zmed / np.median(fc.depth_of(rho_flat))
Cr = Cr * sc_r
Dgt = np.load(os.path.join(D, "scene", "gt_depth.npz"))["depth"][0].astype(np.float64)
stats = dict(dir_vggt=fc.dir_err_deg(Cv, Cgt), dir_ours=fc.dir_err_deg(Cr, Cgt),
             len_vggt=fc.path_len_ratio(Cv, Cgt), len_ours=fc.path_len_ratio(Cr, Cgt), selected=sel["name"])
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in stats.items()})
sp = os.path.join(D, "stats.json")
if not os.path.exists(sp):
    json.dump(stats, open(sp, "w"), indent=1)
ref = json.load(open(sp))
for k in ("dir_vggt", "dir_ours", "len_vggt", "len_ours"):
    assert abs(stats[k] - ref[k]) < 0.05 * max(1, abs(ref[k])), (k, stats[k], ref[k])

# ------------------------------------------------------------------ layout (inches)
# Rules (author, 2 Nov): no text on top of an image; every label sits outside its tile; colour only marks a role
# (red = the model, purple = ours, ochre = measured parallax, dark grey dashed = ground truth); all other text is ink.
W = figstyle.TEXT_W
T = 1.02                     # tile side
G = 0.04                     # gap between tiles
LAB = 0.13                   # label line under each tile
ROWG = LAB + 0.06            # gap between the two rows (holds the labels of the top row)
X_LAB = 0.15                 # row labels (rotated) take this much on the left
Y_DESC = 0.11                # one line at the very bottom: the group labels (a), (b), (c)
Y_BOT = 0.17 + Y_DESC        # label line under the bottom row
Y_TOP = 0.15                 # column titles above the top row
H = Y_BOT + 2 * T + ROWG + Y_TOP
x_f0 = X_LAB
x_f3 = x_f0 + T + G
x_vg = x_f3 + T + 0.17       # a wider gap: evidence | outputs
x_rb = x_vg + T + G
x_td = x_rb + T + 0.08
W_td = W - x_td - 0.01
y_row = {"scene": Y_BOT + T + ROWG, "print": Y_BOT}

fig = plt.figure(figsize=(W, H))


def axes(x, y, w, h, frame=True):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(frame); s_.set_linewidth(0.4); s_.set_color(C["ink"])
    return ax


def text(x, y, s, size=6.5, color=None, ha="center", va="baseline", **kw):
    return fig.text(x / W, y / H, s, ha=ha, va=va, fontsize=size, color=color or C["ink"], **kw)


def under(x, y, mark, s, size=6.3):
    """Label line under a tile: a coloured check / cross (purple = ours right, red = the model wrong), then ink text."""
    if mark:
        col = C["ours"] if mark == "\u2713" else C["base"]
        t = text(x + T / 2, y - 0.045, mark + " " + s, size, va="top", fontfamily=GLYPH)
        # colour only the mark: draw it again on top in its colour, the text stays ink
        bb = t.get_window_extent(fig.canvas.get_renderer())
        x0 = bb.x0 / fig.dpi
        text(x0, y - 0.045, mark, size, color=col, ha="left", va="top", fontfamily=GLYPH, fontweight="bold",
             bbox=dict(fc="white", ec="none", pad=0.1))
    else:
        text(x + T / 2, y - 0.045, s, size, va="top")


cmap = plt.get_cmap(figstyle.DEPTH_CMAP).copy()
cmap.set_bad("#BBBBBB")

for tw in ("scene", "print"):
    y = y_row[tw]
    text(0.065, y + T / 2, "Real scene twin" if tw == "scene" else "Print twin", 7, ha="center", va="center", rotation=90, fontweight="bold")
    ax = axes(x_f0, y, T, T)                                        # frame 0
    ax.imshow(frames[tw][0], interpolation="lanczos")
    ax = axes(x_f3, y, T, T)                                        # frame 3 + parallax
    ax.imshow(frames[tw][3], interpolation="lanczos")
    p, f = PAR[tw]
    ax.quiver(p[:, 0], p[:, 1], f[:, 0], -f[:, 1], color=C["classical"], angles="xy", scale_units="xy", scale=1.0,
              width=0.016, headwidth=3.0, headlength=3.4, headaxislength=3.0, minshaft=1.2, minlength=0,
              edgecolor="white", linewidth=0.3, zorder=5)
    hh, ww = frames[tw][3].shape[:2]
    ax.set_xlim(-0.5, ww - 0.5); ax.set_ylim(hh - 0.5, -0.5)
    under(x_f3, y, "", "Near points shift more" if tw == "scene" else "Every point shifts alike")
    ax = axes(x_vg, y, T, T)                                        # VGGT
    ax.imshow(rho_s if tw == "scene" else rho_p, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    under(x_vg, y, *(("\u2713", "3D, correct") if tw == "scene" else ("\u2717", "The same 3D again")))
    ax = axes(x_rb, y, T, T)                                        # RBA-select
    ax.imshow(rho_s if tw == "scene" else rho_f, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    under(x_rb, y, "\u2713", "Left unchanged" if tw == "scene" else "Flat")

# column titles
yt = Y_BOT + 2 * T + ROWG + 0.045
text(x_f0 + T / 2, yt, "Frame 0", 7)
text(x_f3 + T / 2, yt, "After the camera moves", 7)
text(x_vg + T / 2, yt, "VGGT", 7, color=C["base"], fontweight="bold")
text(x_rb + T / 2, yt, "RBA-select (ours)", 7, color=C["ours"], fontweight="bold")
text(x_td + W_td / 2, yt, "Print twin in 3D", 7)
# frame 0 is the same image in both rows: a double arrow joins the two tiles
from matplotlib.patches import FancyArrowPatch  # noqa: E402
ya, yb = y_row["scene"] - 0.012, Y_BOT + T + 0.012
xa = x_f0 + 0.30
fig.patches.append(FancyArrowPatch((xa / W, ya / H), (xa / W, yb / H), transform=fig.transFigure, arrowstyle="<|-|>,head_length=2.2,head_width=1.3",
                                   lw=0.6, color=C["ink"], shrinkA=0, shrinkB=0))
text(xa + 0.05, (ya + yb) / 2, "Identical", 6.3, ha="left", va="center")
# the camera numbers (path length and direction, stats.json) are in the caption (author, 12 Nov: off the figure)
print("caption numbers: VGGT path %.0fx too short, direction %.0f deg wrong; ours direction %.0f deg off" %
      (1 / stats["len_vggt"], stats["dir_vggt"], stats["dir_ours"]))

# panel groups (a) images, (b) depth maps, (c) top view; what they show is said in the caption
for xa_, xb_, lab_ in ((x_f0, x_f3 + T, "(a)"), (x_vg, x_rb + T, "(b)"), (x_td, x_td + W_td, "(c)")):
    text((xa_ + xb_) / 2, 0.015, lab_, 7, va="bottom", fontweight="bold")

# ------------------------------------------------------------------ (c): the print twin in 3D; cameras magnified below
# Top: one view of the frame-0 camera space (metres; x right, y down, z forward) from the right and above, with a far
# viewer (nearly parallel projection, so lengths compare across the view). Left to right: the four cameras, the
# distance to the print, the print and what each method makes of it. The print is frame 0 as a texture on its true
# plane (exact: the plane is fronto-parallel to camera 0, so the texture is the frame itself; dashed border). VGGT's
# frame-0 points of the print are Lambert-shaded so the surface reads; a dimension line gives their depth range
# (1st-99th percentile). Our flat output is the outline of its frame-0 border pixels at their output depth. Points in
# front of the plane are drawn over the texture, points behind it under (the viewer is on the camera side of the
# plane, so this order is exact).
# Bottom: the cameras span 23 cm and sit 1.75 m in front of the print (an arrow in the strip points to them), so two
# boxes show them magnified in the same view: the real
# cameras (light-grey solids) with VGGT's on the left and with ours on the right.
import cv2  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
VIEW_AZ = float(os.environ.get("FIG1_AZ", 48))   # azimuth of the viewer (deg; 0 = behind the cameras, + = from the right)
VIEW_EL = float(os.environ.get("FIG1_EL", 24))   # elevation (deg, from above)
VIEW_D = 14.0                                    # distance to the target (m): far, nearly parallel projection
VIEW_T = np.array([0.0, 0.0, 1.4])               # point looked at
FR = 0.03                                        # frustum depth (m)
REAL_C, REAL_F = "#8C8C8C", "#D2D2D2"                # real cameras: edge and fill
GREY = "#555555"


class View:
    """Pinhole projection from a viewer at `eye` looking at `target` (world up = -y); screen units are metres at the
    target's distance."""
    def __init__(self, eye, target):
        self.e = np.asarray(eye, float)
        f = np.asarray(target, float) - self.e
        self.d = np.linalg.norm(f)
        self.f = f / self.d
        r = np.cross(self.f, (0.0, -1.0, 0.0))
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)

    def __call__(self, P):
        Q = np.atleast_2d(np.asarray(P, float)) - self.e
        z = Q @ self.f
        return np.c_[Q @ self.r / z, Q @ self.u / z] * self.d, z


a_, e_ = np.radians(VIEW_AZ), np.radians(VIEW_EL)
VW = View(VIEW_T + VIEW_D * np.array([np.sin(a_) * np.cos(e_), -np.sin(e_), -np.cos(a_) * np.cos(e_)]), VIEW_T)
hh, ww = D0p.shape


def unproject(Dm, f):
    yy_, xx_ = np.mgrid[0:hh, 0:ww]
    return np.stack([(xx_ - (ww - 1) / 2) / f * Dm, (yy_ - (hh - 1) / 2) / f * Dm, Dm], -1)


# camera -> frame-0 rotations, for the frustums
R_gt = [np.array(c["R_cw"]).T for c in meta_p["cams"]]
_R0 = fc.quat_R(np.asarray(zp["cam_quats"][0], np.float64))
R_vg = [_R0.T @ fc.quat_R(np.asarray(q, np.float64)) for q in zp["cam_quats"]]
R_rb = [np.eye(3)] + [fc.rodrigues(p[:3]).T for p in np.asarray(sel["cams"], np.float64)]
CAMSETS = {"real": (Cgt, R_gt, REAL_C, 2.4, 6), "ours": (Cr, R_rb, C["ours"], 0.9, 7), "vggt": (Cv, R_vg, C["base"], 0.9, 8)}


def frustum_pts(Cc, R, size=FR):
    a = size / 2
    cn = np.array([[-a, -a, size], [a, -a, size], [a, a, size], [-a, a, size]])
    return np.r_[Cc[None], cn @ R.T + Cc]


def draw_cams(ax_, lwk, which=("real", "ours", "vggt")):
    """Frustums: the real cameras as filled light-grey solids, a method's cameras as wireframes on top."""
    for name in which:
        Cs, Rs, col_, lw_, zo = CAMSETS[name]
        for i in range(4):
            q, _ = VW(frustum_pts(Cs[i], Rs[i]))
            if name == "real":
                faces = [[q[0], q[j], q[j % 4 + 1]] for j in range(1, 5)] + [[q[1], q[2], q[3], q[4]]]
                ax_.add_collection(matplotlib.collections.PolyCollection(faces, facecolors=REAL_F, edgecolors=REAL_C,
                                                                         linewidths=0.5 * lwk, zorder=zo, joinstyle="round"))
                continue
            segs = [[q[0], q[j]] for j in range(1, 5)] + [[q[j], q[j % 4 + 1]] for j in range(1, 5)]
            ax_.add_collection(matplotlib.collections.LineCollection(segs, colors=col_, linewidths=lw_ * lwk, zorder=zo,
                                                                     capstyle="round", joinstyle="round"))


def fit(ax_, q, wi, hi, margin=1.04, dy=0.0):
    """Limits of ax_ (wi x hi inches) so that the points q fit with one scale on both axes; returns units per inch."""
    x0_, x1_, y0_, y1_ = q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()
    sc = max((x1_ - x0_) / wi, (y1_ - y0_) / hi) * margin
    cx_, cy_ = (x0_ + x1_) / 2, (y0_ + y1_) / 2 + dy * sc
    ax_.set_xlim(cx_ - sc * wi / 2, cx_ + sc * wi / 2); ax_.set_ylim(cy_ - sc * hi / 2, cy_ + sc * hi / 2)
    return sc


# layout of the column (inches): the 3D strip on top (the print and what each method makes of it), two camera
# boxes below (the cameras sit 1.75 m in front of the print, too far to show at the strip's scale), their labels
col_top = Y_BOT + 2 * T + ROWG
Y_I0, H_I = Y_BOT, float(os.environ.get("FIG1_IH", 0.62))   # box labels on the same line as (a), (b)
Y_S0 = Y_I0 + H_I + 0.03
H_S = col_top - Y_S0
GAP_I = 0.05
W_I = (W_td - 0.04 - GAP_I) / 2
axm = axes(x_td, Y_S0, W_td, H_S, frame=False)
axm.axis("off")
# VGGT's points of the print (frame 0, every pixel), shaded by the angle between the surface and a light
Pv = unproject(D0p * sc_v, f0)
nrm = np.cross(np.gradient(Pv, axis=1), np.gradient(Pv, axis=0))
nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True) + 1e-12
Ldir = np.array([0.45, -0.75, -0.5]); Ldir /= np.linalg.norm(Ldir)
shade = 0.35 + 0.65 * np.abs(nrm @ Ldir).ravel()
basec = np.array(matplotlib.colors.to_rgb(C["base"]))
colv = np.clip(basec[None] * (shade[:, None] + (1 - shade[:, None]) * 0.25), 0, 1)
Pv = Pv.reshape(-1, 3)
qv, dv = VW(Pv)
order = np.argsort(-dv)
front = Pv[:, 2] < zmed
for m_, zo in ((~front, 1), (front, 4)):
    o_ = order[m_[order]]
    axm.scatter(qv[o_, 0], qv[o_, 1], s=0.09, c=colv[o_], linewidths=0, zorder=zo, rasterized=True)
# the print: frame 0 as a texture on its true plane (one homography warp), dashed border = the true plane
cor = np.array([[0, 0], [ww, 0], [ww, hh], [0, hh]], float) - 0.5
Pc = np.c_[(cor[:, 0] - (ww - 1) / 2) / fgt * zmed, (cor[:, 1] - (hh - 1) / 2) / fgt * zmed, np.full(4, zmed)]
qc, _ = VW(Pc)
X0, X1, Y0, Y1 = qc[:, 0].min(), qc[:, 0].max(), qc[:, 1].min(), qc[:, 1].max()
RES = 1400 / max(X1 - X0, Y1 - Y0)
Hm = cv2.getPerspectiveTransform((cor + 0.5).astype(np.float32),
                                 np.c_[(qc[:, 0] - X0) * RES, (Y1 - qc[:, 1]) * RES].astype(np.float32))
wr = cv2.warpPerspective(np.dstack([frames["print"][0], np.full((hh, ww), 255, np.uint8)]), Hm,
                         (int(np.ceil((X1 - X0) * RES)) + 1, int(np.ceil((Y1 - Y0) * RES)) + 1), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)).astype(float) / 255
wr[..., 3] *= 0.9
axm.imshow(wr, extent=(X0, X1, Y0, Y1), zorder=2, interpolation="bilinear", origin="upper")
axm.plot(np.r_[qc[:, 0], qc[0, 0]], np.r_[qc[:, 1], qc[0, 1]], color=C["oracle"], ls=(0, (2.5, 1.5)), lw=0.8, zorder=3)
# ours: the border of the flat output
Dr_ = fc.depth_of(rho_flat).astype(np.float64) * sc_r
edge = np.r_[[(0, x) for x in range(0, ww, 4)], [(y, ww - 1) for y in range(0, hh, 4)],
             [(hh - 1, x) for x in range(ww - 1, -1, -4)], [(y, 0) for y in range(hh - 1, -1, -4)]]
d_ = Dr_[edge[:, 0], edge[:, 1]]
qe, _ = VW(np.c_[(edge[:, 1] - (ww - 1) / 2) / f_sel * d_, (edge[:, 0] - (hh - 1) / 2) / f_sel * d_, d_])
axm.plot(np.r_[qe[:, 0], qe[0, 0]], np.r_[qe[:, 1], qe[0, 1]], color=C["ours"], lw=1.4, zorder=3.5)
rig = np.concatenate([VW(frustum_pts(Cs[i], Rs[i]))[0] for Cs, Rs, *_ in CAMSETS.values() for i in range(4)])
# VGGT's depth range on the print (1st-99th percentile), as a dimension line over the points
zlo, zhi = np.percentile(D0p * sc_v, [1, 99])
y_dim = float(np.percentile(Pv[:, 1], 0.5)) - 0.10
Pd = np.array([[0.0, y_dim, zlo], [0.0, y_dim, zhi]])
qd, _ = VW(Pd)
# the strip shows the print and the points; it is extended to the lower left so the line to the cameras has room
# a dimension line along the optical axis from the print's lower-left corner to the camera plane (z = 0); only the
# part near the print is drawn, with an arrow head towards the cameras
Pk = Pc[3]                                                         # lower-left corner of the print (x < 0, y > 0)
qa_, _ = VW(np.array([[Pk[0], Pk[1], 0.0], [Pk[0], Pk[1], zmed]]))
dl_ = qa_[1] - qa_[0]
q_tail = qa_[1] - float(os.environ.get("FIG1_TAIL", 0.22)) * dl_  # the part of the line drawn inside the strip
# camera icons (side view: body, viewfinder bump, lens; a glyph, not to scale), lens towards the print. Frame 0 sits at
# the end of the line; frames 1-3 are dashed, see-through copies shifted the way the real cameras move: the screen
# offset of each real camera centre from camera 0 (projected at the camera plane), all scaled by one factor so the
# largest (frame 3, 14.5 cm) is SWEEP_IN inches. Order and ratios of the shifts are the real ones.
ICON_K = float(os.environ.get("FIG1_ICON", 1.25))
CAM_ICON = np.array([[-0.075, -0.045], [0.040, -0.045], [0.040, -0.016], [0.080, -0.034], [0.080, 0.034],
                     [0.040, 0.016], [0.040, 0.045], [0.010, 0.045], [0.000, 0.062], [-0.040, 0.062],
                     [-0.050, 0.045], [-0.075, 0.045]]) * ICON_K       # inches; lens front at x = 0.08 ICON_K
SWEEP_IN = float(os.environ.get("FIG1_SWEEP", 0.38))
u_ = dl_ / np.hypot(*dl_)
v_ = np.array([-u_[1], u_[0]])
if v_[1] < 0:
    v_ = -v_                                                       # viewfinder bump on the upper side
q_cam0 = VW(np.array([Pk[0], Pk[1], 0.0]))[0][0]
d_cam = np.array([VW(np.array([Pk[0], Pk[1], 0.0]) + Cgt[i])[0][0] - q_cam0 for i in range(4)])
d_cam /= np.abs(np.hypot(d_cam[:, 0], d_cam[:, 1])).max()          # largest shift = 1


def cam_icons(sc_):
    c0 = q_tail - u_ * 0.082 * ICON_K * sc_                                # lens front of frame 0 touches the end of the line
    cs = [c0 + d_cam[i] * SWEEP_IN * sc_ for i in range(4)]
    return cs, [c + (CAM_ICON[:, :1] * u_ + CAM_ICON[:, 1:] * v_) * sc_ for c in cs]


pts_s = np.r_[qv, qc, qd, q_tail[None]]
sc3 = fit(axm, pts_s, W_td, H_S, margin=1.11, dy=float(os.environ.get("FIG1_DY", 0.0)))
for _ in range(3):
    sc3 = fit(axm, np.r_[pts_s, np.concatenate(cam_icons(sc3)[1])], W_td, H_S, margin=1.11,
              dy=float(os.environ.get("FIG1_DY", 0.0)))
axm.plot(qd[:, 0], qd[:, 1], color=C["base"], lw=0.7, zorder=6, solid_capstyle="butt")
for k_ in range(2):                                              # end ticks (vertical in the world)
    qt, _ = VW(Pd[k_] + np.array([[0.0, -0.035, 0.0], [0.0, 0.035, 0.0]]))
    axm.plot(qt[:, 0], qt[:, 1], color=C["base"], lw=0.7, zorder=6)
dd_ = qd[1] - qd[0]; ang_d = np.degrees(np.arctan2(dd_[1], dd_[0])); nd_ = np.array([-dd_[1], dd_[0]]) / np.hypot(*dd_)
md_ = qd.mean(0) + nd_ * 0.055 * sc3
axm.text(md_[0], md_[1], f"{zhi - zlo:.1f} m deep", fontsize=5.6, color=C["base"], ha="center", va="center",
         rotation=ang_d, rotation_mode="anchor", fontweight="bold")
# how far the cameras are
axm.plot([qa_[1][0], q_tail[0]], [qa_[1][1], q_tail[1]], color=C["ink"], lw=0.5, ls=(0, (1, 1.5)), zorder=3.4)
nl_ = np.array([-dl_[1], dl_[0]]) / np.hypot(*dl_)
ang_l = np.degrees(np.arctan2(dl_[1], dl_[0]))
ml_ = (qa_[1] + q_tail) / 2 + nl_ * 0.05 * sc3                    # above the line (the camera copies are below)
axm.text(ml_[0], ml_[1], f"{zmed:.2f} m", fontsize=5.6, color=C["ink"], ha="center", va="center", rotation=ang_l,
         rotation_mode="anchor")
cam_cs, cam_polys = cam_icons(sc3)
rf_ = matplotlib.colors.to_rgb(REAL_F)
for i in (3, 2, 1):                                                # frames 1-3: dashed, see-through
    axm.add_patch(plt.Polygon(cam_polys[i], closed=True, fc=(*rf_, 0.45), ec=(0.43, 0.43, 0.43, 0.85), lw=0.5,
                              ls=(0, (2.0, 1.2)), zorder=5.6, joinstyle="round"))
axm.add_patch(plt.Polygon(cam_polys[0], closed=True, fc=REAL_F, ec="#6E6E6E", lw=0.6, zorder=6, joinstyle="round"))
if os.environ.get("FIG1_NUM", "1") == "1":                         # frame numbers, as in the boxes below
    for i in range(4):
        q_ = cam_cs[i] + (v_ * 0.084 + u_ * 0.028) * ICON_K * sc3
        axm.text(q_[0], q_[1], str(i), fontsize=4.6, color=C["ink"], ha="center", va="center", zorder=7)
x_i = [x_td + 0.02, x_td + 0.02 + W_I + GAP_I]
axi = []
for k_, which in enumerate((("real", "vggt"), ("real", "ours"))):
    a_i = axes(x_i[k_], Y_I0, W_I, H_I, frame=True)
    for s_ in a_i.spines.values():
        s_.set_color(GREY); s_.set_linewidth(0.5)
    draw_cams(a_i, 1.0, which)
    isc = fit(a_i, rig, W_I, H_I, margin=1.17, dy=0.05)
    axi.append(a_i)
# frame numbers above the real cameras and a 5 cm bar (across the line of sight at the cameras' distance), left box
for k_ in range(2):
    for i in range(4):                                           # frame number above each real camera
        q, _ = VW(frustum_pts(Cgt[i], R_gt[i]))
        axi[k_].annotate(str(i), xy=(q[:, 0].mean(), q[:, 1].max()), xytext=(0, 1.5), textcoords="offset points",
                         fontsize=5.0, color=C["ink"], ha="center", va="bottom")
d_rig = float(VW(Cgt.mean(0))[1][0])
xl_, yl_ = axi[0].get_xlim(), axi[0].get_ylim()
sb0 = np.array([xl_[0] + 0.06 * isc, yl_[0] + 0.07 * isc])
sbl = 0.05 * VW.d / d_rig
axi[0].plot([sb0[0], sb0[0] + sbl], [sb0[1], sb0[1]], color=C["ink"], lw=0.8, solid_capstyle="butt")
axi[0].text(sb0[0] + sbl + 0.03 * isc, sb0[1], "5 cm", fontsize=5.0, color=C["ink"], ha="left", va="center")
under(x_i[0] + W_I / 2 - T / 2, Y_I0, "✗", "VGGT", 5.8)
under(x_i[1] + W_I / 2 - T / 2, Y_I0, "✓", "Ours", 5.8)
# legend, top left of the strip (short: the dimension line already says what VGGT does)
hnd = [Line2D([], [], ls="none", marker="o", ms=3.2, color=C["base"]),
       Line2D([], [], ls="-", lw=1.4, color=C["ours"]),
       Line2D([], [], ls=(0, (2.5, 1.5)), lw=0.8, color=C["oracle"]),
       Line2D([], [], ls="none", marker=">", ms=3.6, mfc=REAL_F, mec=REAL_C, mew=0.5)]
lab = ["VGGT", "Ours", "True plane", "Real cameras"]
leg = axm.legend(hnd, lab, loc="upper left", frameon=False, fontsize=5.6, handlelength=1.5, handletextpad=0.4,
                 labelspacing=0.25, borderaxespad=0.0, borderpad=0.1)
print("panel c: view az %.0f el %.0f; strip %.2f x %.2f in, boxes %.2f x %.2f in; VGGT depth range %.2f m" %
      (VIEW_AZ, VIEW_EL, W_td, H_S, W_I, H_I, zhi - zlo))

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig1_teaser.{ext}"), dpi=300)
print("wrote fig1_teaser.pdf/png", W, round(H, 2))
