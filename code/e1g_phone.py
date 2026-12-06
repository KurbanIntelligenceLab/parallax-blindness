"""E1g: phone-gyroscope demo of RBA-select on Sensor Logger recordings (iPhone 15 Pro back camera, landscape 1920 x 1080, 30 fps).

A recording folder: Camera/<epoch_ms>.mp4 (with a timed-metadata track 'sensor_logger.epoch_timestamp': one ns epoch per frame,
entry i <-> decoded frame i), Gyroscope.csv (time [ns epoch], seconds_elapsed, z, y, x; rad/s, iOS-calibrated, device axes).
Every step below is decision-free: no RBA output is read; the rule later sees only the 4 frames and, in gyro mode, 3 rotations.
  window  main motion window from the image motion: |phase-correlation shift| of consecutive frames (480 x 270 grey, Hann window,
          x4 = px at 1920), centred 5-frame mean, threshold 2 x its clip median (the tremor level; motion fills < 1/3 of a
          clip), gaps < 0.3 s closed, the run holding the peak. (The gyro rate misses slides with little rotation.)
          4 frames at t = 0, T/3, 2T/3, T over the run's frames (ingest_captures.pick_indices), then the ingest layout: sq (centre
          square, 518, the decision variant) and ns crops, meta.json, lists, qc, clips.json (ingest_captures functions, unchanged).
  gyro    camera rotation frame 0 -> k in the camera frame (OpenCV: x right, y down, z forward; x_k = R x_0 + t, rba_oracle's
          convention): R = R_cd D^T R_cd^T, D = prod exp([w dt]x) over [t_0 + delta, t_k + delta] (gyro_eth.integ_rot, no extra
          bias: the CSV is iOS-calibrated); R_cd = device -> camera axis map, delta = gyro clock minus frame clock.
  calib   on a rotation clip of a far scene: LK tracks (full-res, pairs across the motion) fitted by K R(delta, R_cd) K^-1 over the
          24 proper axis maps, delta in [-100, 100] ms and a free focal (pseudo-Huber 1 px); then the visual rotation (R free per
          pair, focal f_vis fitted from the images alone) against the gyro rotation: residual angle in deg.
  s       baseline / scene depth (label only) from RAFT flow 0 -> 3 (960 x 540, forward-backward checked, textured, inside the sq
          crop), the gyro rotation fixed: real scene: translation direction from t . (R x0 x x3) = 0 (IRLS), frame-0 depths in units
          of |t|, s = 1 / median depth; monitor: plane homography K (R + t' n^T) K^-1, s = |t'| (= t / d). Rough uncertainty: 5-95 %
          over 200 draws of a gyro error N(0, sigma_R^2) per axis, a focal error N(0, 2 %) and a point bootstrap.
Usage:
  e1g_phone.py calib  --rec DIR --out calib.json
  e1g_phone.py ingest --recs DIR[,DIR..] --names N[,N..] --kinds rot|sweep,.. --truth 3d|flat,.. --scene S --calib calib.json
                      --out captures/_ingest/<batch> --remote_root $S/captures [--twin_of SCENE]
  e1g_phone.py sest   --batch_dir captures/_ingest/<batch> --calib calib.json
"""
import argparse, glob, json, os, struct, subprocess, sys, tempfile

import numpy as np
import cv2
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation as Rot, Slerp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ingest_captures as I
from gyro_eth import integ_rot

WIN_K, WIN_GAP, WIN_SMOOTH = 2.0, 0.3, 5
DELTAS = np.arange(-0.100, 0.1001, 0.001)
SIGMA_ETH_DEG = 0.0654
# expected map for the landscape back camera with the phone's top to the left (sensor-native orientation; no rotation tag):
# x_cam = -y_dev, y_cam = -x_dev, z_cam = -z_dev (rows: camera axes in device coordinates)
R_CD_EXPECTED = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], float)


# ----------------------------------------------------------------------------- recording

def axis_maps():
    """The 24 proper signed permutation matrices (device -> camera axis maps)."""
    out = []
    for p in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]):
        for sg in np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).T.reshape(-1, 3):
            M = np.zeros((3, 3)); M[[0, 1, 2], p] = sg
            if np.linalg.det(M) > 0:
                out.append(M)
    return out


def frame_epochs(mp4):
    """Per-frame epoch (s) from the Sensor Logger timed-metadata track (16-byte packets: 8-byte header, big-endian ns)."""
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", mp4, "-map", "0:d:0", "-c", "copy", "-f", "data", "-"], capture_output=True).stdout
    if len(b) < 16 or len(b) % 16:
        raise RuntimeError(f"{mp4}: no epoch metadata track ({len(b)} bytes)")
    return np.array([struct.unpack(">Q", b[i + 8:i + 16])[0] for i in range(0, len(b), 16)], np.float64) / 1e9


def read_recording(rec):
    mp4 = sorted(glob.glob(os.path.join(rec, "Camera", "*.mp4")))[0]
    e0 = int(os.path.basename(mp4).split(".")[0]) / 1e3
    info = I.probe(mp4)
    ft = frame_epochs(mp4) - e0
    n = min(info["n"], len(ft))
    g = np.genfromtxt(os.path.join(rec, "Gyroscope.csv"), delimiter=",", names=True)
    return {"mp4": mp4, "epoch0": e0, "n": n, "fps": info["fps"], "w": info["w"], "h": info["h"], "ft": ft[:n],
            "n_meta": int(len(ft)), "gt": g["time"] / 1e9 - e0, "gw": np.stack([g["x"], g["y"], g["z"]], 1)}


def decode(mp4, idx=None, scale=None, gray=False):
    """Decoded frames (BGR or grey uint8), all or the listed indices, optionally resized to scale = (w, h)."""
    vf = []
    if idx is not None:
        vf.append("select='" + "+".join(f"eq(n\\,{i})" for i in idx) + "'")
    if scale is not None:
        vf.append(f"scale={scale[0]}:{scale[1]}:flags=area")
    with tempfile.TemporaryDirectory() as td:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", mp4] + (["-vf", ",".join(vf)] if vf else []) + ["-fps_mode", "passthrough", os.path.join(td, "f%05d.png")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stderr[-300:])
        files = sorted(glob.glob(os.path.join(td, "f*.png")))
        ims = [cv2.imread(f, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR) for f in files]
    if idx is not None and len(ims) != len(idx):
        raise RuntimeError(f"{mp4}: decoded {len(ims)} of {len(idx)} frames")
    return ims


# ----------------------------------------------------------------------------- motion window

def image_speed(mp4):
    """|phase-correlation shift| between consecutive frames (480 x 270 grey), in px of the 1920-wide frame; length n - 1."""
    ims = [x.astype(np.float32) for x in decode(mp4, scale=(480, 270), gray=True)]
    win = cv2.createHanningWindow((480, 270), cv2.CV_32F)
    sh = np.array([cv2.phaseCorrelate(ims[i], ims[i + 1], win)[0] for i in range(len(ims) - 1)])
    return np.linalg.norm(sh, axis=1) * 4.0, sh * 4.0


def motion_window(speed, fps, k=WIN_K, gap_s=WIN_GAP, smooth=WIN_SMOOTH):
    """First and last frame index of the main motion run. speed[i] = motion between frames i and i + 1."""
    v = np.convolve(speed, np.ones(smooth) / smooth, "same")
    thr = k * float(np.median(v))
    on = v > thr
    gap = int(round(gap_s * fps))
    idx = np.where(on)[0]
    for a, b in zip(idx[:-1], idx[1:]):                                  # close short gaps
        if 1 < b - a <= gap + 1:
            on[a:b] = True
    p = int(np.argmax(v))
    if not on[p]:
        raise RuntimeError("no motion above the threshold")
    a = p
    while a > 0 and on[a - 1]:
        a -= 1
    b = p
    while b < len(on) - 1 and on[b + 1]:
        b += 1
    return a, b + 1, {"thr_px": thr, "median_px": float(np.median(v)), "peak_px": float(v[p])}   # frames a .. b + 1


# ----------------------------------------------------------------------------- gyro rotations

def gyro_R(rec, i0, ik, delta, R_cd):
    """Camera rotation frame i0 -> ik (x_k = R x_0), gyro_eth.integ_rot over the frame times + delta, no bias."""
    D = integ_rot(rec["gt"], rec["gw"], rec["ft"][i0] + delta, rec["ft"][ik] + delta, np.zeros(3))
    return R_cd @ D.as_matrix().T @ R_cd.T


class FastGyro:
    """Orientation integrated once at the gyro samples (first order), slerped at any time: D(ta, tb) = Q(ta)^T Q(tb). Used only
    for the calibration grid; the rotations given to the rule come from gyro_R (integ_rot)."""
    def __init__(self, t, w):
        Q = [Rot.identity()]
        for i in range(len(t) - 1):
            Q.append(Q[-1] * Rot.from_rotvec(0.5 * (w[i] + w[i + 1]) * (t[i + 1] - t[i])))
        self.s = Slerp(t, Rot.concatenate(Q))

    def D(self, ta, tb):
        return (self.s(np.atleast_1d(ta)).inv() * self.s(np.atleast_1d(tb))).as_matrix()


def project_rot(p, R, f, c):
    """x1 = K R K^-1 x0 for pixel points p [n, 2]."""
    x = np.c_[(p - c) / f, np.ones(len(p))] @ R.T
    return x[:, :2] / x[:, 2:3] * f + c


def phuber(e, s=1.0):
    return s * s * (np.sqrt(1 + (e / s) ** 2) - 1)


# ----------------------------------------------------------------------------- calibration (rotation clip)

def lk_pairs(frames, pairs, max_pts=600):
    """LK tracks (forward-backward < 0.5 px) for frame-index pairs of a list of full-res grey frames."""
    out = []
    for i, j in pairs:
        p0 = cv2.goodFeaturesToTrack(frames[i], max_pts, 0.01, 25)
        if p0 is None:
            out.append((np.zeros((0, 2)), np.zeros((0, 2)))); continue
        lk = dict(winSize=(31, 31), maxLevel=5, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))
        p1, st, _ = cv2.calcOpticalFlowPyrLK(frames[i], frames[j], p0, None, **lk)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(frames[j], frames[i], p1, None, **lk)
        ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - p0, axis=2)[:, 0] < 0.5)
        out.append((p0[ok, 0].astype(np.float64), p1[ok, 0].astype(np.float64)))
    return out


def fit_rot_visual(p0, p1, f, c, R0=None):
    """Pure-rotation fit with a known focal: rotation (camera frame) minimising the pseudo-Huber px error."""
    r0 = np.zeros(3) if R0 is None else Rot.from_matrix(R0).as_rotvec()
    r = least_squares(lambda v: (project_rot(p0, Rot.from_rotvec(v).as_matrix(), f, c) - p1).ravel(), r0, loss="huber", f_scale=1.0)
    return Rot.from_rotvec(r.x).as_matrix()


def fit_focal_visual(tracks, c, f0=1400.0):
    """Focal from the images alone: shared f and a free rotation per pair (pure-rotation homographies)."""
    n = len(tracks)

    def res(x):
        f = np.exp(x[0])
        return np.concatenate([(project_rot(p0, Rot.from_rotvec(x[1 + 3 * k:4 + 3 * k]).as_matrix(), f, c) - p1).ravel() for k, (p0, p1) in enumerate(tracks)])
    x0 = np.r_[np.log(f0), np.zeros(3 * n)]
    r = least_squares(res, x0, loss="huber", f_scale=1.0)
    return float(np.exp(r.x[0])), [Rot.from_rotvec(r.x[1 + 3 * k:4 + 3 * k]).as_matrix() for k in range(n)]


def calib_cost(tracks, Rs, c, f_bounds=(800.0, 3000.0)):
    """Best focal and its mean pseudo-Huber error for fixed per-pair rotations."""
    P0 = [t[0] for t in tracks]; P1 = [t[1] for t in tracks]

    def cost(lf):
        f = np.exp(lf)
        return float(np.mean(np.concatenate([phuber(np.linalg.norm(project_rot(a, R, f, c) - b, axis=1)) for a, b, R in zip(P0, P1, Rs)])))
    r = minimize_scalar(cost, bounds=np.log(f_bounds), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x)), float(r.fun)


def calibrate(rec, a, b, margin=0.3, steps=(2, 4, 8), maps=None):
    """Axis map, clock offset and focal from a rotation clip (frames a..b plus a margin); returns a dict."""
    fps = rec["fps"]
    lo, hi = max(0, a - int(margin * fps)), min(rec["n"] - 1, b + int(margin * fps))
    frames = decode(rec["mp4"], gray=True)[lo:hi + 1]
    c = np.array([(rec["w"] - 1) / 2, (rec["h"] - 1) / 2])
    pairs = [(i, i + s) for s in steps for i in range(0, len(frames) - s, 2)]
    tr = lk_pairs(frames, pairs)
    keep = [k for k, t in enumerate(tr) if len(t[0]) >= 50]
    pairs = [pairs[k] for k in keep]; tr = [tr[k] for k in keep]
    ft = rec["ft"][lo:hi + 1]
    fg = FastGyro(rec["gt"], rec["gw"])
    maps = axis_maps() if maps is None else maps
    grid = []
    for mi, M in enumerate(maps):                                         # coarse: every map, delta every 10 ms
        for d in DELTAS[::10]:
            Rs = [M @ fg.D(ft[i] + d, ft[j] + d)[0].T @ M.T for i, j in pairs]
            f, cst = calib_cost(tr, Rs, c)
            grid.append((cst, mi, float(d), f))
    grid.sort()
    best_map = grid[0][1]; M = maps[best_map]
    fine = []
    for d in DELTAS:                                                     # fine: best map, delta every 1 ms
        Rs = [M @ fg.D(ft[i] + d, ft[j] + d)[0].T @ M.T for i, j in pairs]
        f, cst = calib_cost(tr, Rs, c)
        fine.append((cst, float(d), f))
    cst, delta, f_g = min(fine)
    # visual rotation (focal from the images alone) vs the gyro rotation (integ_rot), per pair
    f_vis, Rv = fit_focal_visual(tr[::max(1, len(tr) // 25)], c, f_g)
    sub = list(range(0, len(tr), max(1, len(tr) // 25)))
    ang, ang_rel, rms_px = [], [], []
    for k, Rvk in zip(sub, Rv):
        i, j = pairs[k]
        Rg = M @ integ_rot(rec["gt"], rec["gw"], ft[i] + delta, ft[j] + delta, np.zeros(3)).as_matrix().T @ M.T
        e = np.degrees(Rot.from_matrix(Rvk @ Rg.T).magnitude())
        th = np.degrees(Rot.from_matrix(Rg).magnitude())
        ang.append(float(e)); ang_rel.append(float(e / max(th, 1e-6)))
        rms_px.append(float(np.median(np.linalg.norm(project_rot(tr[k][0], Rg, f_vis, c) - tr[k][1], axis=1))))
    others = sorted([g for g in grid if g[1] != best_map])[0]
    return {"map": M.tolist(), "map_is_expected": bool(np.allclose(M, R_CD_EXPECTED)), "delta_s": delta, "f_gyro_px": f_g, "f_vis_px": f_vis,
            "cost": cst, "cost_next_map": others[0], "next_map": maps[others[1]].tolist(), "n_pairs": len(pairs),
            "n_tracks_med": int(np.median([len(t[0]) for t in tr])), "frames": [int(lo), int(hi)],
            "resid_deg": {"median": float(np.median(ang)), "p90": float(np.percentile(ang, 90)), "max": float(np.max(ang)), "n": len(ang)},
            "resid_rel_median": float(np.median(ang_rel)), "gyro_px_err_median_at_fvis": float(np.median(rms_px)),
            "delta_curve": [[d, c_] for c_, d, _ in fine][::5]}


def offset_only(rec, a, b, M, f, margin=0.3, steps=(2, 4, 8)):
    """Clock offset of another clip with the axis map and focal fixed (consistency check; parallax biases it slightly)."""
    fps = rec["fps"]
    lo, hi = max(0, a - int(margin * fps)), min(rec["n"] - 1, b + int(margin * fps))
    frames = decode(rec["mp4"], gray=True)[lo:hi + 1]
    c = np.array([(rec["w"] - 1) / 2, (rec["h"] - 1) / 2])
    pairs = [(i, i + s) for s in steps for i in range(0, len(frames) - s, 2)]
    tr = lk_pairs(frames, pairs)
    ft = rec["ft"][lo:hi + 1]
    fg = FastGyro(rec["gt"], rec["gw"])
    best = None
    for d in DELTAS:
        e = np.concatenate([phuber(np.linalg.norm(project_rot(p0, M @ fg.D(ft[i] + d, ft[j] + d)[0].T @ M.T, f, c) - p1, axis=1))
                            for (i, j), (p0, p1) in zip(pairs, tr) if len(p0) >= 50])
        if best is None or e.mean() < best[0]:
            best = (float(e.mean()), float(d))
    return best[1], best[0]


# ----------------------------------------------------------------------------- s estimate (label only)

def tdir_known_R(x0, x1, R, iters=10):
    """Unit translation t (x1 ~ R x0 Z + t) from the epipolar constraint t . (R x0 x x1) = 0, IRLS (Cauchy, scale from the MAD)."""
    A = np.cross(x0 @ R.T, x1)
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    w = np.ones(len(A))
    for _ in range(iters):
        t = np.linalg.svd(A * w[:, None], full_matrices=False)[2][-1]
        r = A @ t; sc = max(1.4826 * np.median(np.abs(r)), 1e-9)
        w = 1.0 / np.sqrt(1 + (r / (2.385 * sc)) ** 2)
    return t


def depths_known_R(x0, x1, R, t):
    """Frame-0 depth Z of each point (x1 ~ Z R x0 + t), least squares on the cross product."""
    a = np.cross(x1, x0 @ R.T); b = np.cross(x1, np.broadcast_to(t, x1.shape))
    return -np.sum(a * b, 1) / np.maximum(np.sum(a * a, 1), 1e-18)


def s_real(p0, p1, R, f, c):
    """s = |t| / median frame-0 depth for a rigid scene, rotation known."""
    x0 = np.c_[(p0 - c) / f, np.ones(len(p0))]; x1 = np.c_[(p1 - c) / f, np.ones(len(p1))]
    t = tdir_known_R(x0, x1, R)
    Z = depths_known_R(x0, x1, R, t)
    if np.median(Z) < 0:
        t, Z = -t, -Z
    return 1.0 / float(np.median(Z)), t


def s_plane(p0, p1, R, f, c):
    """s = |t| / d for a plane: H = K (R + t' n^T) K^-1 fitted with R fixed (t' 3, n 2 angles; Huber 1 px)."""
    def H(x):
        n = np.array([np.sin(x[3]) * np.cos(x[4]), np.sin(x[3]) * np.sin(x[4]), np.cos(x[3])])
        return R + np.outer(x[:3], n)

    def res(x):
        y = np.c_[(p0 - c) / f, np.ones(len(p0))] @ H(x).T
        return (y[:, :2] / y[:, 2:3] * f + c - p1).ravel()
    best = None
    for th0 in (0.05, 0.3):
        for ph0 in (0.0, 1.6, 3.1, 4.7):
            r = least_squares(res, np.r_[0, 0, 0, th0, ph0], loss="huber", f_scale=1.0)
            if best is None or r.cost < best.cost:
                best = r
    return float(np.linalg.norm(best.x[:3])), best.x


def s_with_uncertainty(p0, p1, R, f, c, kind, sigma_deg, n_draw=200, seed=0):
    fn = s_real if kind == "real" else s_plane
    s0 = fn(p0, p1, R, f, c)[0]
    rng = np.random.default_rng(seed); draws = []
    for _ in range(n_draw):
        E = Rot.from_rotvec(np.radians(rng.normal(0, sigma_deg, 3))).as_matrix()
        fj = f * (1 + rng.normal(0, 0.02))
        b = rng.integers(0, len(p0), min(len(p0), 2000))
        draws.append(fn(p0[b], p1[b], E @ R, fj, c)[0])
    return s0, float(np.percentile(draws, 5)), float(np.percentile(draws, 95))


# ----------------------------------------------------------------------------- subcommands

def cmd_calib(a):
    rec = read_recording(a.rec)
    sp, _ = image_speed(rec["mp4"])
    i0, i1, wi = motion_window(sp, rec["fps"])
    out = calibrate(rec, i0, i1)
    out.update(rec=os.path.abspath(a.rec), window=[int(i0), int(i1)], window_info=wi, n_frames=rec["n"], n_meta=rec["n_meta"],
               frame0_minus_file_epoch_ms=float(rec["ft"][0] * 1e3))
    if a.check:
        out["check"] = {}
        for r2 in a.check.split(","):
            rc = read_recording(r2)
            sp2, _ = image_speed(rc["mp4"]); j0, j1, _ = motion_window(sp2, rc["fps"])
            d, cst = offset_only(rc, j0, j1, np.array(out["map"]), out["f_vis_px"])
            out["check"][os.path.basename(r2.rstrip("/"))] = {"delta_s": d, "cost": cst, "window": [int(j0), int(j1)]}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "delta_curve"}, indent=1))


def cmd_ingest(a):
    cal = json.load(open(a.calib))
    M, delta = np.array(cal["map"]), float(cal["delta_s"])
    recs, names = a.recs.split(","), a.names.split(",")
    kinds, truth = a.kinds.split(","), a.truth.split(",")
    out = a.out; batch = os.path.basename(out.rstrip("/"))
    for d in ("lists", "qc"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    cj = os.path.join(out, "clips.json")
    clips = json.load(open(cj)) if os.path.exists(cj) else []
    gj = os.path.join(out, "gyro.json")
    gyro = json.load(open(gj)) if os.path.exists(gj) else {}
    remote_batch = f"{a.remote_root}/{batch}"
    for rdir, name, kind, tr in zip(recs, names, kinds, truth):
        rec = read_recording(rdir)
        sp, sh = image_speed(rec["mp4"])
        w0, w1, wi = motion_window(sp, rec["fps"])
        run = list(range(w0, w1 + 1))
        idx = [run[j] for j in I.pick_indices(len(run))]
        frames = decode(rec["mp4"], idx=idx)
        h, w = frames[0].shape[:2]
        sq = [I.square_crop(f) for f in frames]; box = sq[0][1]; sq = [x[0] for x in sq]
        ns = [I.nonsquare(f) for f in frames]
        Rk = [gyro_R(rec, idx[0], i, delta, M) for i in idx[1:]]
        ang = [float(np.degrees(Rot.from_matrix(R).magnitude())) for R in Rk]
        meta = {"clip": name, "scene": a.scene, "kind": kind, "d_cm": None, "b_cm": None, "s": None, "truth": tr, "twin_of": a.twin_of or "",
                "video": os.path.relpath(rec["mp4"], os.path.dirname(os.path.abspath(rdir.rstrip("/")))), "recording": os.path.abspath(rdir),
                "frame_idx": idx, "n_frames": rec["n"], "fps": rec["fps"], "src_hw": [h, w], "sq_box": list(box), "ns_hw": list(ns[0].shape[:2]),
                "duration_s": float(rec["ft"][idx[-1]] - rec["ft"][idx[0]]), "has_mask": False, "window": [int(w0), int(w1)], "window_info": wi,
                "t_frames_s": [float(rec["ft"][i]) for i in idx], "gyro_angle_deg": ang,
                "net_image_shift_px": [float(x) for x in sh[w0:w1].sum(0)]}
        for variant, imgs in (("sq", sq), ("ns", ns)):
            d = os.path.join(out, variant, name)
            os.makedirs(d, exist_ok=True)
            for k, im in enumerate(imgs):
                cv2.imwrite(os.path.join(d, f"{k:02d}.png"), im)
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        sheet = np.concatenate([cv2.resize(f, (320, int(round(320 * h / w)))) for f in frames], 1)
        cv2.imwrite(os.path.join(out, "qc", name + ".jpg"), sheet)
        clips = [c for c in clips if c["clip"] != name] + [meta]
        gyro[name] = {"R": [R.tolist() for R in Rk], "angle_deg": ang, "delta_s": delta, "map": M.tolist(), "frame_idx": idx,
                      "convention": "x_k = R x_0 + t, OpenCV camera axes, frame 0 -> k"}
        print(f"  {name}: {rec['n']} frames, window {w0}-{w1} ({(w1 - w0) / rec['fps']:.2f} s, thr {wi['thr_px']:.2f} px/frame), idx {idx}, "
              f"gyro angle 0->k {np.round(ang, 2).tolist()} deg, net shift {np.round(meta['net_image_shift_px'], 0).tolist()} px")
    clips.sort(key=lambda c: c["clip"])
    for variant in ("sq", "ns"):
        open(os.path.join(out, "lists", variant + ".txt"), "w").write("\n".join(f"{remote_batch}/{variant}/{c['clip']}" for c in clips) + "\n")
    json.dump(clips, open(cj, "w"), indent=1)
    json.dump(gyro, open(gj, "w"), indent=1)
    json.dump({"batch": batch, "remote_batch": remote_batch, "cluster": "bigred", "calib": os.path.abspath(a.calib)}, open(os.path.join(out, "batch.json"), "w"))
    print(f"[ingest] {len(clips)} clips -> {out}")


def cmd_sest(a):
    from refine_mc import Flow
    from refine_ra import textured_sample
    import torch
    cal = json.load(open(a.calib))
    f_full = float(cal["f_vis_px"])
    sig = max(SIGMA_ETH_DEG, float(cal["resid_deg"]["median"]) / np.sqrt(3))
    clips = json.load(open(os.path.join(a.batch_dir, "clips.json")))
    gy = json.load(open(os.path.join(a.batch_dir, "gyro.json")))
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    flow = Flow(dev)
    res = {}
    for c in clips:
        rec = read_recording(c["recording"])
        W, H = 960, 540; sc = W / rec["w"]
        ims = [cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in decode(rec["mp4"], idx=c["frame_idx"], scale=(W, H))]
        f = f_full * sc; cc = np.array([(W - 1) / 2, (H - 1) / 2])
        fl, ok = flow(ims[0], ims[-1])
        fl, ok = fl.cpu().numpy(), ok.cpu().numpy()
        p0 = textured_sample(ims[0], ok)
        p1 = p0 + fl[p0[:, 1].astype(int), p0[:, 0].astype(int)]
        x0b, y0b, sb = [v * sc for v in c["sq_box"]]
        insq = (p0[:, 0] >= x0b) & (p0[:, 0] < x0b + sb) & (p0[:, 1] >= y0b) & (p0[:, 1] < y0b + sb)
        rng = np.random.default_rng(0)
        R = np.asarray(gy[c["clip"]]["R"][-1])
        kind = "real" if c["truth"] == "3d" else "plane"
        ent = {"kind_estimator": kind, "n_pts_sq": int(insq.sum()), "n_pts_full": int(len(p0)), "sigma_R_deg": sig, "f_px_960": f}
        for tag, m in (("sq", insq), ("full", np.ones(len(p0), bool))):
            sel = np.where(m)[0]
            if len(sel) > 6000:
                sel = rng.choice(sel, 6000, replace=False)
            s0, lo, hi = s_with_uncertainty(p0[sel], p1[sel], R, f, cc, kind, sig)
            ent[f"s_{tag}"] = [s0, lo, hi]
            if kind == "real":
                ent[f"s_{tag}_tdir"] = s_real(p0[sel], p1[sel], R, f, cc)[1].tolist()
            else:
                ent[f"s_{tag}_plane_x"] = s_plane(p0[sel], p1[sel], R, f, cc)[1].tolist()
        # rotation-free check: the image motion the gyro rotation leaves unexplained (median px at 960)
        ent["resid_after_gyro_px_960"] = float(np.median(np.linalg.norm(project_rot(p0[insq], R, f, cc) - p1[insq], axis=1)))
        ent["flow_med_px_960"] = float(np.median(np.linalg.norm(p1[insq] - p0[insq], axis=1)))
        res[c["clip"]] = ent
        print(f"  {c['clip']}: s_sq {ent['s_sq'][0]:.4f} [{ent['s_sq'][1]:.4f}, {ent['s_sq'][2]:.4f}], full {ent['s_full'][0]:.4f}; "
              f"flow {ent['flow_med_px_960']:.1f} px, left after gyro rotation {ent['resid_after_gyro_px_960']:.1f} px (960 wide)", flush=True)
    json.dump(res, open(os.path.join(a.batch_dir, "s_est.json"), "w"), indent=1)
    for c in clips:                                                       # s is a label: copied into clips.json / meta.json
        c["s"] = res[c["clip"]]["s_sq"][0]
        for variant in ("sq", "ns"):
            json.dump(c, open(os.path.join(a.batch_dir, variant, c["clip"], "meta.json"), "w"))
    json.dump(clips, open(os.path.join(a.batch_dir, "clips.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("calib"); p.add_argument("--rec", required=True); p.add_argument("--out", required=True)
    p.add_argument("--check", default="", help="other recordings: clock offset with map and focal fixed")
    p = sp.add_parser("ingest"); p.add_argument("--recs", required=True); p.add_argument("--names", required=True)
    p.add_argument("--kinds", required=True); p.add_argument("--truth", required=True); p.add_argument("--scene", required=True)
    p.add_argument("--twin_of", default=""); p.add_argument("--calib", required=True); p.add_argument("--out", required=True)
    p.add_argument("--remote_root", default="<scratch_root>/captures")
    p = sp.add_parser("sest"); p.add_argument("--batch_dir", required=True); p.add_argument("--calib", required=True)
    a = ap.parse_args()
    {"calib": cmd_calib, "ingest": cmd_ingest, "sest": cmd_sest}[a.cmd](a)
