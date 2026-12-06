"""Shared helpers for the figures that draw real data: saved model outputs (npz from run_models.py / refine_ba.py /
rba_apply.py), inverse-depth display, the relief family of Sec. 4.2 (refine_ba's formulas), camera centres and
top-down projections.

Conventions
- Inverse depth is shown with one colour map (figstyle.DEPTH_CMAP), bright = near, per tile or per row as stated in the
  caption; pixels beyond a plane's horizon are grey.
- Camera centres are in frame-0 camera coordinates (x right, z forward), each output scaled so that its frame-0 median
  depth equals the true median depth (meta.json z_med), as in fig1_example.py.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def npz(path):
    return np.load(path, allow_pickle=False)


def meta(path):
    return json.load(open(path))


# ------------------------------------------------------------------ refine_ba's formulas (pilot/src/refine_ba.py)
def frame0_grid(z):
    """frame-0 depth, normalised coordinates, inverse depth and its layout plane pc (refine_ba.frame0_grid)."""
    D0 = z["depth_z"][0].astype(np.float64)
    h, w = D0.shape
    wm = float(z["res_hw"][1]) if "res_hw" in z.files else float(z["res"])
    f0 = float(z["focal_px"][0]) * w / wm
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    yy, xx = np.mgrid[0:h, 0:w]
    U, V = (xx - c[0]) / f0, (yy - c[1]) / f0
    rho0 = 1.0 / np.maximum(D0, 1e-6)
    cm = np.zeros((h, w), bool)
    cm[int(.1 * h):int(.9 * h), int(.1 * w):int(.9 * w)] = True
    pc, *_ = np.linalg.lstsq(np.c_[U[cm], V[cm], np.ones(cm.sum())], rho0[cm], rcond=None)
    return D0, U, V, rho0, pc, f0


def relief_rho(rho0, U, V, pc, lam, da=0.0, db=0.0, fs=1.0):
    """Inverse depth of the family member rho_lambda (Eq. 1): lam = 1 model, 0 slanted plane, -1 flipped relief."""
    return (1 - lam) * (pc[0] * U + pc[1] * V + pc[2] + da * U / fs + db * V / fs) + lam * rho0


def depth_of(rho):
    return (1.0 / np.maximum(rho, 1e-6)).astype(np.float32)


def inv_for_display(rho):
    rho = np.array(rho, np.float64)
    rho[~np.isfinite(rho) | (rho <= 1e-6)] = np.nan
    return rho


def relief_value(D):
    """The paper's relief: spread (std) of inverse depth around its best-fitting plane, over the central 80 %,
    relative to the median inverse depth."""
    h, w = D.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rho = 1.0 / np.maximum(D, 1e-6)
    m = np.isfinite(rho) & (D > 0)
    m[:int(.1 * h)] = m[int(.9 * h):] = False
    m[:, :int(.1 * w)] = m[:, int(.9 * w):] = False
    A = np.c_[xx[m], yy[m], np.ones(m.sum())]
    c, *_ = np.linalg.lstsq(A, rho[m], rcond=None)
    return float(np.std(rho[m] - A @ c) / np.median(rho[m]))


# ------------------------------------------------------------------ cameras
def quat_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rodrigues(r):
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def gt_centres(m):
    """Camera centres from meta.json (R_cw, t_cw: world -> camera), in frame-0 camera coordinates."""
    return np.array([-np.array(c["R_cw"]).T @ np.array(c["t_cw"]) for c in m["cams"]])


def model_centres(z, scale=1.0):
    """Camera centres of a model's output in frame-0 camera coordinates. run_models.py stores cam2world poses:
    cam_quats (x, y, z, w) and cam_trans = the camera centre in the model's world frame (the identity for frame 0 in
    VGGT; not necessarily in pi3 / Pi3X). Centres are expressed relative to frame 0 and rotated into its camera frame."""
    Cw = np.asarray(z["cam_trans"], np.float64)
    R0 = quat_R(np.asarray(z["cam_quats"][0], np.float64))
    return (Cw - Cw[0]) @ R0 * scale          # R0^T (C_k - C_0) for each row


def topdown(D, f, step=5, band=None):
    """(x, z) of frame-0 points of depth map D (focal f, principal point at the centre), optionally for image rows
    inside band = (lo, hi) as fractions of the height."""
    h, w = D.shape
    yy, xx = np.mgrid[0:h:step, 0:w:step]
    d = D[::step, ::step]
    ok = np.isfinite(d) & (d > 0)
    if band is not None:
        ok &= (yy > band[0] * h) & (yy < band[1] * h)
    x = (xx - (w - 1) / 2) / f * d
    return x[ok], d[ok]


def dir_err_deg(Cs, Cgt):
    errs = []
    for k in range(1, len(Cs)):
        a, b = Cs[k] - Cs[0], Cgt[k] - Cgt[0]
        errs.append(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))
    return float(np.mean(errs))


def path_len_ratio(Cs, Cgt):
    return float(np.max(np.linalg.norm(Cs[1:] - Cs[0], axis=1)) / np.max(np.linalg.norm(Cgt[1:] - Cgt[0], axis=1)))


# ------------------------------------------------------------------ plane twins (F8b) for a print window
def selected_twin(zb, out):
    """The plane-twin candidate with the lowest total cost (rba_twins in an F8b full-sequence npz), its frame-0
    inverse depth and its camera centres (scaled like the model output). The rebuild of the stored candidate
    'current' must reproduce the stored frame-0 depth."""
    D0, U, V, rho0, pc, f0 = frame0_grid(zb)
    tw = json.loads(str(out["rba_twins"]))
    cur = {cd["name"]: cd for cd in tw["candidates"]}["current"]
    st = out["depth_z"][0].astype(np.float64)
    dcur = 1 / np.maximum(relief_rho(rho0, U, V, pc, 0.0, cur["da"], cur["db"], cur["fs"]), 1e-6)
    ok = np.isfinite(st) & (st < 1e5)
    assert np.max(np.abs(dcur[ok] - st[ok]) / st[ok]) < 1e-5, "plane rebuild does not reproduce the stored candidate"
    sel = min(tw["candidates"], key=lambda cd: cd["cost_total"])
    rho = relief_rho(rho0, U, V, pc, 0.0, sel["da"], sel["db"], sel["fs"])
    Cr = [np.zeros(3)]
    for p in np.asarray(sel["cams"], np.float64):
        Cr.append(-rodrigues(p[:3]).T @ p[3:])
    return sel, rho, np.array(Cr), f0 * sel["fs"]


def to_uint8(img):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    return img[..., :3]
