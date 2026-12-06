"""Fig. 5 v2 DRAFT (12 Nov 2026, author: show the method's failures in the supplement, not in the main figure).
Two outputs, same tile style as fig6_qualitative.py (frame 0 | VGGT | RBA-select, one label line):
  fig6_qualitative_v2.pdf/.png  main text, six examples, no failure panel:
     row 1, one room in three captures: the real corridor (kept), its photo on a monitor (flattened), its photo printed
            on paper (flattened; clip koridor1print_d27_b2.08, the corridor print slide with s nearest 0.08, as in
            figS_phone_twins.py);
     row 2: the 3DVI poster and the ETH3D print twin of fig6_qualitative.py (flattened), and a second real room of our
            phone captures (open office, kubikul1_d300_b15, the slide with s nearest 0.08: kept).
  figS_failures.pdf/.png        supplement, the three failure modes named in Sec. 5.4: the TUM floor with the wrong
     plane twin and the ARKit room flattened by mistake (both from fig6_qualitative.py), and a screen the rule misses
     (koridor1monitor_d30_b2.1, s = 0.07: the gate stays closed, output unchanged).
Phone clips: VGGT ("base") and rule ("final") outputs of the frozen run, data/phone_twins/<batch>/out (as
figS_phone_twins.py); frames are the anonymised copies in data/anon/twins/. Nothing is recomputed.
Run: python fig6_qualitative_v2.py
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
C, INK = figstyle.C, figstyle.C["ink"]
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..")
GLYPH = ["Arial", "Arial Unicode MS", "DejaVu Sans"]


def npz(*p):
    return fc.npz(os.path.join(DATA, *p))


def inv0(z):
    return fc.inv_for_display(1.0 / np.maximum(z["depth_z"][0].astype(np.float64), 1e-6))


def kept(folder):
    """An example the rule leaves unchanged: final.npz frame 0 equals the base output."""
    zb, zf = npz(folder, "base.npz"), npz(folder, "final.npz")
    assert float(zf["rba_decision"]) == 1.0 and np.array_equal(zb["depth_z"][0], zf["depth_z"][0])
    return inv0(zb), inv0(zb), dict(gate=int(zf["rba_gate"]), lr0=float(zf["rba_hyp"][5]))


def rule_plane(folder):
    """An example flattened by rba_apply: final.npz frame 0 equals the flat plane rebuilt from rba_raw's fields."""
    zr, zf = npz(folder, "rba_raw.npz"), npz(folder, "final.npz")
    assert int(zr["ra_flag"]) == 3 and float(zr["rba_decision"]) == 1.0
    assert float(zf["rba_decision"]) == 0.0 and str(zf["rba_rule"]) == "region:5000:0.3"
    D0, U, V, rho0, pc, f0 = fc.frame0_grid(zr)
    lam, da, db, fs = (float(v) for v in zr["rba_hyp_params"][1])
    rho = fc.relief_rho(rho0, U, V, pc, lam, da, db, fs)
    assert np.array_equal(fc.depth_of(rho), zf["depth_z"][0])
    return inv0(zr), fc.inv_for_display(rho), dict(gate=int(zr["rba_gate"]), lr0=float(zr["rba_hyp"][5]))


def twin_plane(folder):
    """An example flattened with F8b plane twins: the candidate with the lowest cost."""
    zb, out = npz(folder, "base_vggt.npz"), npz(folder, "f8b_full.npz")
    assert float(out["rba_decision"]) == 0.0 and str(out["rba_rule"]) == "region:5000:0.3"
    if os.path.exists(os.path.join(DATA, folder, "rba_raw.npz")):
        assert np.array_equal(zb["depth_z"][0], npz(folder, "rba_raw.npz")["depth_z"][0])
    sel, rho, Cr, f_sel = fc.selected_twin(zb, out)
    return inv0(zb), fc.inv_for_display(rho), dict(selected=sel["name"], lr0=float(out["rba_hyp"][5]))


def phone(batch, clip, expect):
    """One of our phone clips: base and final outputs of the frozen run; the decision must be the expected one."""
    def loader(_folder):
        base = os.path.join(DATA, "phone_twins", batch, "out/vggt/sq/base/vggt",
                            f"__scratch_root__captures__{batch}__sq__{clip}.npz")
        zb, zf = fc.npz(base), fc.npz(base.replace("/base/", "/final/"))
        dec, same = float(zf["rba_decision"]), np.array_equal(zb["depth_z"][0], zf["depth_z"][0])
        assert (dec == 0.0 and not same) if expect == "flattened" else (dec == 1.0 and same), (clip, dec, same)
        return inv0(zb), inv0(zf), dict(decision=dec, gate=int(zf["rba_gate"]) if "rba_gate" in zf.files else None)
    return loader


# 9 Nov (H18): our phone frames are drawn from anonymised copies (person behind the glass door, sticker blurred; made by
# anon_photos.py). The model outputs come from the original frames.
ANON = {"phone_corridor/koridor1_d300_b25": "anon/fig5_corridor_room_00.png",
        "fig6/screen_b6.3": "anon/fig5_corridor_monitor_00.png",
        "print:koridor1": "anon/twins/koridor1print_d27_b2.08.png",
        "room:kubikul1": "anon/twins/kubikul1_d300_b15.png",
        "monitor:koridor1": "anon/twins/koridor1monitor_d30_b2.1.png"}

MAIN = [  # (folder or key, loader, subject line, source line, good?, verdict)
    ("phone_corridor/koridor1_d300_b25", kept, "Real corridor", "our phone, $s$ = 0.08", True, "kept"),
    ("fig6/screen_b6.3", rule_plane, "Corridor on a monitor", "our phone, $s$ = 0.21", True, "flattened"),
    ("print:koridor1", phone("prints4_1106", "koridor1print_d27_b2.08", "flattened"), "Corridor on paper",
     "our phone, $s$ = 0.08", True, "flattened"),
    ("fig6/dvi_poster", twin_plane, "3DVI poster", "3DVI stereo pair, $s$ = 0.10", True, "flattened"),
    ("fig6/eth_print", twin_plane, "ETH3D print twin", "ETH3D, $s$ = 0.08", True, "flattened"),
    ("room:kubikul1", phone("prints4_1106", "kubikul1_d300_b15", "kept"), "Real open office",
     "our phone, $s$ = 0.05", True, "kept"),
]
FAIL = [
    ("fig6/tum_floor", twin_plane, "TUM floor", "TUM fr3, $s$ = 0.08", False, "wrong plane twin"),
    ("fig6/ark_room", rule_plane, "ARKit room", "ARKitScenes, $s$ = 0.01", False, "wrongly flattened"),
    ("monitor:koridor1", phone("twin4_1029", "koridor1monitor_d30_b2.1", "kept"), "Monitor, head-on slide",
     "our phone, $s$ = 0.07", False, "missed"),
]

# ------------------------------------------------------------------ layout (inches)
# Compact layout (2 Nov, writing session for the author: back in the main text, about half the old height, like the
# RobustVGGT qualitative figures): two rows of three examples; each example is frame 0 | VGGT | RBA-select side by side,
# one label line under it. Column names once, above the top row. No text on any image.
W = figstyle.TEXT_W
NCOL = 3                       # examples per row
g = 0.025                      # gap between the three tiles of one example
GX = 0.16                      # gap between examples
T = (W - 0.02 - NCOL * 2 * g - (NCOL - 1) * GX) / (3 * NCOL)
T = min(T, 0.67)
EXW = 3 * T + 2 * g
X0 = (W - (NCOL * EXW + (NCOL - 1) * GX)) / 2
HEAD = 0.12                    # column names
LABH = 0.155                   # label line under a row
ROWG = 0.035
def axes(x, y, w, h):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color(INK)
    return ax


def text(x, y, s, size=6.2, color=None, ha="center", va="baseline", **kw):
    return fig.text(x / W, y / H, s, ha=ha, va=va, fontsize=size, color=color or INK, **kw)


def draw(tiles, outname):
    global fig, H
    nrow = (len(tiles) + NCOL - 1) // NCOL
    H = HEAD + nrow * (T + LABH) + (nrow - 1) * ROWG
    fig = plt.figure(figsize=(W, H))
    cmap = plt.get_cmap(figstyle.DEPTH_CMAP).copy()
    cmap.set_bad("#BBBBBB")
    R = fig.canvas.get_renderer()
    log = {}
    for i, (folder, fn, subject, source, good, verdict) in enumerate(tiles):
        row, col = divmod(i, NCOL)
        x = X0 + col * (EXW + GX)
        y = H - HEAD - T - row * (T + LABH + ROWG)
        rb, ro, info = fn(folder)
        both = np.concatenate([rb[np.isfinite(rb)], ro[np.isfinite(ro)]])
        vmin, vmax = np.percentile(both, [2, 98])
        ax = axes(x, y, T, T)
        ax.imshow(plt.imread(os.path.join(DATA, ANON.get(folder, os.path.join(folder, "00.png")))), interpolation="lanczos")
        for k, rho in ((1, rb), (2, ro)):
            axm = axes(x + k * (T + g), y, T, T)
            axm.imshow(rho, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        if row == 0:
            for k, (name, c_) in enumerate([("Frame 0", INK), ("VGGT", C["base"]), ("RBA-select", C["ours"])]):
                text(x + k * (T + g) + T / 2, H - HEAD + 0.035, name, 6.4, color=c_,
                     fontweight="normal" if k == 0 else "bold")
        # label: coloured mark, then subject and verdict in ink
        mark = "\u2713" if good else "\u2717"
        t = text(x + EXW / 2, y - 0.04, f"{mark} {subject}: {verdict}", 6.2, va="top", fontfamily=GLYPH)
        bb = t.get_window_extent(R)
        text(bb.x0 / fig.dpi, y - 0.04, mark, 6.2, color=C["ours"] if good else C["base"], ha="left", va="top",
             fontfamily=GLYPH, fontweight="bold", bbox=dict(fc="white", ec="none", pad=0.1))
        log[folder] = dict(info, source=source)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{outname}.{ext}"), dpi=300)
    print("wrote", outname, W, round(H, 2), "tile", round(T, 3))
    for k, v in log.items():
        print(f"  {k}: {v}")
    plt.close(fig)


draw(MAIN, "fig6_qualitative_v2")
draw(FAIL, "figS_failures")
