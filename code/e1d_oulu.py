"""E1d: OULU-NPU (Boulkenafet et al., FG 2017) real-face and print-attack phone videos -> 4-frame windows for base VGGT and the
frozen RBA-select rule (face anti-spoofing as a real test of "a flat picture read as 3D").

Data (licence: research only, NO sharing with any third party): Dev_files / Test_files, Phone_Session_User_File.avi (front camera
of 6 phones, ~5 s, held as for authentication; portrait 1080 x 1920 MJPEG, no rotation metadata; File 1 real, 2 print1, 3 print2,
4 / 5 video replay) and Phone_Session_User_File.txt (one row per decoded frame, 0-based: frame, x / y left eye, x / y right eye in
the decoded frame; zeros = detection failed). Videos and frames stay on Quartz scratch; no frame or face image is written anywhere
else and nothing here makes a picture for a report. Nothing here runs a model. Untrusted data: run with `python -I`, paths as args.

  python -I e1d_oulu.py selftest --out selftest.json [--reps 40]               s estimator on synthetic tracks with known s
  python -I e1d_oulu.py select   --vid DIR --set dev|test --out DIR --remote_root DIR [--procs P] [--files 1,2,3,4,5]
                                                                                windows, s, sheet check, sq/<win>/00..03.png, lists
  python -I e1d_oulu.py report   --win DIR [--out JSON]                        selection statistics per class (no model output)

Window (one per video): frames a, a + round((n-1-a)/3), a + round(2(n-1-a)/3), n-1 of the n decoded frames (t = 0, T/3, 2T/3, T
as ingest_captures.py), a = first frame with a valid eye detection (a <= A_MAX, else the video is dropped).
Crop: ONE fixed square per window in source pixels, from the frame-a eyes only: side = M_SIDE x inter-eye distance (IED), centre
= eye midpoint + OFF_DOWN x IED along the face's down direction (perpendicular to the eye line), shifted into the frame if needed;
the same box in all 4 frames (no per-frame warping, parallax untouched); resized to 518 with cv2.INTER_AREA.
Face mask (relief region, frame a, 518 grid): ellipse centred at eye midpoint + MASK_C x IED down, semi-axes MASK_A x IED along the
eye line and MASK_B x IED down (forehead to chin, cheek to cheek).
s (independent of the method, approximate): Shi-Tomasi corners inside the frame-a face ellipse tracked with pyramidal LK (forward-
backward check) to every window frame and to <= 8 auxiliary frames; RANSAC homography a -> k; a -> last decomposed with an assumed
K (f = F_ASSUMED px for the 1920 px long side, principal point at the frame centre); of the physically valid solutions the plane
normal agreeing best with the decompositions of the other frames is kept; s = |t| / median plane depth over the crop (the twins'
s = |C_3 - C_0| / median depth). On a real face the surface is not a plane, so s is a homography approximation there.
Sheet check (prints: does the crop lie on the printed sheet?): a texture-filtered grid over the whole frame (half resolution)
tracked a -> each window frame; residual to the face-region homography; outlier share in the face ellipse, in the crop outside
the ellipse (ring) and outside the crop. Points on one sheet share the homography; background or the sheet edge does not.
"""
import argparse, json, os, sys, zlib
import numpy as np

F_ASSUMED = 1300.0           # px along the 1920 px side: 35 mm-equivalent ~23 mm on the 4:3 sensor diagonal (front cameras 22-24 mm)
M_SIDE = 3.0                 # crop side / IED
OFF_DOWN = 0.5               # crop centre below the eye midpoint, in IED
MASK_C, MASK_A, MASK_B = 0.45, 0.95, 1.35
A_MAX = 15
RES = 518
BINS = [(0.0, 0.02), (0.02, 0.04), (0.04, 0.10), (0.10, np.inf)]
CLASS = {1: "real", 2: "print", 3: "print", 4: "replay", 5: "replay"}
SEED = 0


# ----------------------------------------------------------------------------------------------------------------- names / eyes

def parse_name(stem):
    p, s, u, f = (int(v) for v in stem.split("_"))
    return dict(phone=p, session=s, user=u, file=f, cls=CLASS[f])


def load_eyes(path):
    """{frame: (L[2], R[2])} for rows with a valid detection (all four coordinates > 0)."""
    E = np.loadtxt(path, delimiter=",", ndmin=2)
    out = {}
    for row in E:
        if np.all(row[1:5] > 0):
            out[int(row[0])] = (row[1:3].astype(float), row[3:5].astype(float))
    return out, len(E)


def face_geom(L, R):
    """IED, eye midpoint, unit eye-line vector u, unit down vector d (perpendicular to u, image y down)."""
    e = R - L
    ied = float(np.linalg.norm(e))
    u = e / ied
    d = np.array([-u[1], u[0]])
    if d[1] < 0:
        d = -d
    return ied, (L + R) / 2.0, u, d


def crop_box(L, R, W, H):
    """(x0, y0, side) integer box in source px and a flag 'shifted' (the box had to be moved to stay inside the frame)."""
    ied, m, u, d = face_geom(L, R)
    side = int(round(min(M_SIDE * ied, W, H)))
    c = m + OFF_DOWN * ied * d
    x0 = int(round(c[0] - side / 2.0)); y0 = int(round(c[1] - side / 2.0))
    xs = int(np.clip(x0, 0, W - side)); ys = int(np.clip(y0, 0, H - side))
    return (xs, ys, side), bool(xs != x0 or ys != y0)


def ellipse_params(L, R, box=None, res=RES):
    """Face ellipse (cx, cy, a, b, theta_rad) in source px (box None) or on the res x res grid of the crop box."""
    ied, m, u, d = face_geom(L, R)
    c = m + MASK_C * ied * d
    a, b = MASK_A * ied, MASK_B * ied
    th = float(np.arctan2(u[1], u[0]))
    if box is not None:
        x0, y0, s = box
        k = res / float(s)
        c = (c - np.array([x0, y0])) * k
        a, b = a * k, b * k
    return [float(c[0]), float(c[1]), float(a), float(b), th]


def ellipse_mask(ep, h, w, pts=None):
    """Boolean mask of an ellipse (cx, cy, a, b, theta) on an h x w pixel grid (pixel centres at +0.5), or for given points [N, 2]."""
    cx, cy, a, b, th = ep
    if pts is None:
        yy, xx = np.mgrid[0:h, 0:w]
        X, Y = xx + 0.5 - cx, yy + 0.5 - cy
    else:
        X, Y = pts[:, 0] - cx, pts[:, 1] - cy
    c, s = np.cos(th), np.sin(th)
    qx = c * X + s * Y; qy = -s * X + c * Y
    return (qx / a) ** 2 + (qy / b) ** 2 <= 1.0


def window_frames(a, n):
    return [a, a + int(round((n - 1 - a) / 3.0)), a + int(round(2 * (n - 1 - a) / 3.0)), n - 1]


def s_bin(s):
    for i, (lo, hi) in enumerate(BINS):
        if lo <= s < hi:
            return i
    return -1


# ----------------------------------------------------------------------------------------------------------------- s estimator

def K_of(f, W, H):
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])


def box_rays(f, W, H, box, n=15):
    x0, y0, s = box
    g = (np.arange(n) + 0.5) / n
    xx, yy = np.meshgrid(x0 + g * s, y0 + g * s)
    pts = np.c_[xx.ravel(), yy.ravel(), np.ones(n * n)]
    return (np.linalg.inv(K_of(f, W, H)) @ pts.T).T


def fit_h(p0, pk, thr=1.5):
    """RANSAC homography (seeded) -> (H, inlier mask) or (None, None) with < 8 points."""
    import cv2
    if len(p0) < 8:
        return None, None
    cv2.setRNGSeed(SEED)
    Hm, m = cv2.findHomography(p0.astype(np.float64), pk.astype(np.float64), cv2.RANSAC, thr, maxIters=2000, confidence=0.999)
    if Hm is None:
        return None, None
    return Hm / Hm[2, 2], m.ravel().astype(bool)


def decomp(Hm, K, pts0):
    """Physically valid decompositions (R, t, n) of Hm (plane n.X = 1 in camera 0): plane in front of both cameras at pts0."""
    import cv2
    num, Rs, ts, ns = cv2.decomposeHomographyMat(Hm, K)
    m0 = (np.linalg.inv(K) @ np.c_[pts0, np.ones(len(pts0))].T).T
    out = []
    for R, t, n in zip(Rs, ts, ns):
        n = n.ravel(); t = t.ravel()
        d0 = m0 @ n
        if np.any(d0 <= 0):
            continue
        X0 = m0 / d0[:, None]
        if np.any(((R @ X0.T).T + t)[:, 2] <= 0):
            continue
        out.append((R, t, n))
    return out


def s_from_tracks(p0, tracks, last, f, W, H, box):
    """s of a window from reference points p0 [N, 2] and tracks {frame: (pk [N, 2], valid [N])}; 'last' = the window's last frame.
    Returns dict(s, s_alt, n_sol, n_pts, inl, rmse, rot_deg, disp_med)."""
    nan = float("nan")
    res = dict(s=nan, s_alt=nan, n_sol=0, n_pts=0, inl=nan, rmse=nan, rot_deg=nan, disp_med=nan)
    K = K_of(f, W, H)
    Hs = {}
    for k, (pk, ok) in tracks.items():
        Hm, inl = fit_h(p0[ok], pk[ok])
        if Hm is not None:
            Hs[k] = (Hm, p0[ok][inl], pk[ok][inl], inl)
    if last not in Hs:
        return res
    Hm, a0, ak, inl = Hs[last]
    pr = (Hm @ np.c_[a0, np.ones(len(a0))].T).T
    res.update(n_pts=int(len(inl)), inl=float(inl.mean()), rmse=float(np.sqrt(np.mean(np.sum((pr[:, :2] / pr[:, 2:] - ak) ** 2, 1)))),
               disp_med=float(np.median(np.linalg.norm(ak - a0, axis=1))))
    sols = decomp(Hm, K, a0)
    res["n_sol"] = len(sols)
    if not sols:
        # no physically valid plane (a near-pure rotation leaves t ~ 0 and the normal undefined): fronto-parallel fallback,
        # s = smallest |t| of the raw decompositions (t is in units of the plane distance), flagged by n_sol = 0
        import cv2
        _, _, ts, _ = cv2.decomposeHomographyMat(Hm, K)
        res["s"] = res["s_alt"] = float(min(np.linalg.norm(t) for t in ts))
        R0 = np.linalg.inv(K) @ Hm @ K
        res["rot_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(R0 / np.cbrt(np.linalg.det(R0))) - 1) / 2, -1, 1))))
        return res
    others = {k: decomp(v[0], K, v[1]) for k, v in Hs.items() if k != last}
    votes = []
    for R, t, n in sols:
        angs = [min(np.degrees(np.arccos(np.clip(abs(n @ nk), -1, 1))) for _, _, nk in sk) for sk in others.values() if sk]
        votes.append(float(np.mean(angs)) if angs else 0.0)
    order = np.argsort(votes, kind="stable")
    rays = box_rays(f, W, H, box)

    def s_of(t, n):
        z = 1.0 / (rays @ n)
        return float(np.linalg.norm(t) / np.median(z)) if np.all(z > 0) else nan
    R, t, n = sols[order[0]]
    res["s"] = s_of(t, n)
    res["s_alt"] = s_of(sols[order[1]][1], sols[order[1]][2]) if len(sols) > 1 else res["s"]
    res["rot_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return res


def lk_track(g0, gk, p0, fb_max):
    """Pyramidal LK g0 -> gk and back; returns (pk [N, 2], valid [N])."""
    import cv2
    prm = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    q = p0.reshape(-1, 1, 2).astype(np.float32)
    pk, st, _ = cv2.calcOpticalFlowPyrLK(g0, gk, q, None, **prm)
    pb, st2, _ = cv2.calcOpticalFlowPyrLK(gk, g0, pk, None, **prm)
    fb = np.linalg.norm(pb.reshape(-1, 2) - p0, axis=1)
    hh, ww = g0.shape
    pkr = pk.reshape(-1, 2)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < fb_max) & (pkr[:, 0] >= 0) & (pkr[:, 0] < ww) & (pkr[:, 1] >= 0) & (pkr[:, 1] < hh)
    return pkr.astype(np.float64), ok


# ----------------------------------------------------------------------------------------------------------------- synthetic check

def synth_tracks(rng, s_true, motion, noise, relief, W=1080, H=1920, f=F_ASSUMED):
    """Face-sized point set (frame-0 eye geometry as in the data) on a tilted plane, optionally with a face-like relief, seen by a
    camera that translates by s_true x median crop depth over 4 frames and turns a little. Returns p0, tracks, box, true s."""
    K = K_of(f, W, H); Ki = np.linalg.inv(K)
    ied = rng.uniform(170, 240)
    m = np.array([W / 2 + rng.uniform(-80, 80), H / 2 + rng.uniform(-300, 200)])
    ang = np.radians(rng.uniform(-8, 8))
    L = m - 0.5 * ied * np.array([np.cos(ang), np.sin(ang)]); R = m + 0.5 * ied * np.array([np.cos(ang), np.sin(ang)])
    box, _ = crop_box(L, R, W, H)
    ep = ellipse_params(L, R)
    # points: random inside the face ellipse
    cand = np.c_[rng.uniform(ep[0] - ep[3], ep[0] + ep[3], 4000), rng.uniform(ep[1] - ep[3], ep[1] + ep[3], 4000)]
    p0 = cand[ellipse_mask(ep, 0, 0, cand)][:400]
    tilt = np.radians(rng.uniform(0, 25)); az = rng.uniform(0, 2 * np.pi)
    n = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
    mr = (Ki @ np.c_[p0, np.ones(len(p0))].T).T
    X = mr / (mr @ n)[:, None]                                            # plane n.X = 1
    if relief:                                                            # nose bump towards the camera, cheeks receding
        ied_m = ied / f * np.median(X[:, 2])                              # IED in scene units at the face depth
        u = np.array([np.cos(ang), np.sin(ang)]); d = np.array([-u[1], u[0]])
        rel = p0 - (m + 0.6 * ied * d)                                    # relative to the nose tip, px
        xu, yd = (rel @ u) / ied, (rel @ d) / ied
        dz = (-0.40 * np.exp(-(xu ** 2 + yd ** 2) / (2 * 0.25 ** 2)) + 0.45 * (xu / MASK_A) ** 2) * ied_m   # ~ -2.5 cm / +2.8 cm
        X = mr / mr[:, 2:] * (X[:, 2:] + dz[:, None])
    rays = box_rays(f, W, H, box, 25)
    zmed = float(np.median(1.0 / (rays @ n)))
    b = s_true * zmed
    if motion == "lateral":
        dirv = np.r_[rng.normal(size=2), 0.0]
    elif motion == "forward":
        dirv = np.array([0.0, 0.0, rng.choice([-1, 1])]) + np.r_[rng.normal(scale=0.2, size=2), 0]
    else:
        dirv = rng.normal(size=3)
    dirv /= np.linalg.norm(dirv)
    w = rng.normal(size=3); w *= np.radians(rng.uniform(0, 3)) / np.linalg.norm(w)
    import cv2
    tracks = {}
    for k in (1, 2, 3):
        C = (k / 3.0) * b * dirv
        Rk = cv2.Rodrigues((k / 3.0) * w.reshape(3, 1))[0]
        x = (K @ (Rk @ (X - C).T)).T
        pk = x[:, :2] / x[:, 2:] + rng.normal(scale=noise, size=(len(X), 2))
        tracks[k] = (pk, np.ones(len(X), bool))
    p0n = p0 + rng.normal(scale=noise, size=p0.shape)
    return p0n, tracks, box, s_true


def cmd_selftest(a):
    rng = np.random.default_rng(SEED)
    levels = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.15]
    res = []
    for relief in (False, True):
        for motion in ("lateral", "forward", "random"):
            for noise in (0.0, 0.3, 0.6, 1.0):
                for fmul in (1.0, 0.8, 1.25):
                    for s_true in levels:
                        for rep in range(a.reps):
                            p0, tr, box, _ = synth_tracks(rng, s_true, motion, noise, relief)
                            e = s_from_tracks(p0, tr, 3, F_ASSUMED * fmul, 1080, 1920, box)
                            res.append(dict(relief=relief, motion=motion, noise=noise, fmul=fmul, s_true=s_true, s=e["s"], rmse=e["rmse"]))
    summ = {}
    print("relief motion noise fmul | per s_true: median s_est (s_true 0) or s_est/s_true, % same bin | true>=.05 -> est>=.04 | true<.04 -> est>=.04")
    keys = sorted({(r["relief"], r["motion"], r["noise"], r["fmul"]) for r in res}, key=lambda k: (k[0], k[1], k[2], abs(k[3] - 1)))
    for key in keys:
        rr = [r for r in res if (r["relief"], r["motion"], r["noise"], r["fmul"]) == key]
        cell, line = {}, []
        for s_true in levels:
            q = [r for r in rr if r["s_true"] == s_true and np.isfinite(r["s"])]
            v = np.median([r["s"] if s_true == 0 else r["s"] / s_true for r in q]) if q else float("nan")
            same = np.mean([s_bin(r["s"]) == s_bin(s_true) for r in q]) if q else float("nan")
            cell[str(s_true)] = dict(n=len(q), median=float(v), same_bin=float(same))
            line.append(f"{v:5.3f}/{100 * same:3.0f}")
        hi = [r["s"] >= 0.04 for r in rr if r["s_true"] >= 0.05 and np.isfinite(r["s"])]
        lo = [r["s"] >= 0.04 for r in rr if r["s_true"] < 0.04 and np.isfinite(r["s"])]
        cell["ge05_est_ge04"] = float(np.mean(hi)); cell["lt04_est_ge04"] = float(np.mean(lo))
        cell["nan_share"] = float(np.mean([not np.isfinite(r["s"]) for r in rr]))
        summ["|".join(map(str, key))] = cell
        print(f"{'face' if key[0] else 'plane':5s} {key[1]:8s} {key[2]:.1f} {key[3]:.2f} | " + " ".join(line) +
              f" | {100 * cell['ge05_est_ge04']:3.0f}% | {100 * cell['lt04_est_ge04']:3.0f}%")
    json.dump(dict(f=F_ASSUMED, reps=a.reps, levels=levels, summary=summ), open(a.out, "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------- per video

def grid_points(g, step, frac=0.05):
    """Grid points (pixel centres) of a grey image with enough texture (min eigenvalue > frac x its 95th percentile)."""
    import cv2
    ev = cv2.cornerMinEigenVal(g, 7, 3)
    ys, xs = np.mgrid[step // 2:g.shape[0]:step, step // 2:g.shape[1]:step]
    v = ev[ys, xs]
    keep = v > frac * np.percentile(ev, 95)
    return np.c_[xs[keep], ys[keep]].astype(np.float64)


def sheet_check(gs, frames, ep_src, box):
    """Outlier shares (residual > 2 px full res) to the face homography over the 3 window pairs, at half resolution."""
    import cv2
    h = {k: cv2.resize(gs[k], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for k in frames}
    g0 = h[frames[0]]
    P = grid_points(g0, 12)
    epH = [ep_src[0] / 2, ep_src[1] / 2, ep_src[2] / 2, ep_src[3] / 2, ep_src[4]]
    inface = ellipse_mask(epH, 0, 0, P)
    x0, y0, s = (v / 2.0 for v in box)
    inbox = (P[:, 0] >= x0) & (P[:, 0] < x0 + s) & (P[:, 1] >= y0) & (P[:, 1] < y0 + s)
    resid = np.zeros(len(P)); valid = np.ones(len(P), bool)
    disp = []
    for k in frames[1:]:
        pk, ok = lk_track(g0, h[k], P, 0.5)
        Hm, _ = fit_h(P[ok & inface], pk[ok & inface], 1.0)
        if Hm is None:
            return dict(ok=False)
        pr = (Hm @ np.c_[P, np.ones(len(P))].T).T
        resid = np.maximum(resid, np.linalg.norm(pr[:, :2] / pr[:, 2:] - pk, axis=1))
        valid &= ok
        disp.append(float(np.median(np.linalg.norm(pk[ok & inface] - P[ok & inface], axis=1))) * 2)
    out = (resid > 1.0) & valid
    reg = dict(face=inface & valid, ring=inbox & ~inface & valid, outside=~inbox & valid)
    res = dict(ok=True, face_disp_px=disp)
    for nm, m in reg.items():
        res[f"n_{nm}"] = int(m.sum())
        res[f"out_{nm}"] = float(out[m].mean()) if m.sum() >= 20 else float("nan")
    return res


def process_video(args):
    vid_path, out_root, remote_root, set_name, write = args
    import cv2
    cv2.setNumThreads(1)
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    meta = parse_name(stem)
    win = f"{set_name}_{stem}"
    rec = dict(win=win, video=stem, set=set_name, **meta)
    try:
        eyes, n_rows = load_eyes(os.path.splitext(vid_path)[0] + ".txt")
    except Exception as e:                                                # noqa: BLE001
        return dict(rec, drop="eye_file", err=str(e)[:200])
    cap = cv2.VideoCapture(vid_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS)); orient = float(cap.get(cv2.CAP_PROP_ORIENTATION_META))
    n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = 0
    while cap.grab():                                                     # count decodable frames (no frame kept)
        n += 1
    cap.release()
    rec.update(n_frames=n, n_frames_meta=n_meta, n_eye_rows=n_rows, n_eye_valid=len(eyes), fps=fps, orientation_meta=orient)
    if n < 8:
        return dict(rec, drop="short")
    cand = [k for k in range(min(A_MAX + 1, n)) if k in eyes]
    if not cand:
        return dict(rec, drop="no_eyes")
    a0 = cand[0]
    fr = window_frames(a0, n)
    span = fr[-1] - fr[0]
    aux = [k for k in range(fr[0] + 1, fr[-1]) if k not in fr][:: max(1, span // 9)][:8]
    need = set(fr) | set(aux)
    cap = cv2.VideoCapture(vid_path)
    frames_bgr, i = {}, 0
    while i <= max(need) and cap.grab():
        if i in need:
            frames_bgr[i] = cap.retrieve()[1]
        i += 1
    cap.release()
    if not need <= set(frames_bgr):
        return dict(rec, drop="decode")
    Hh, Ww = frames_bgr[fr[0]].shape[:2]
    rec.update(W=Ww, H=Hh)
    L, R = eyes[a0]
    ied, mid, u, d = face_geom(L, R)
    box, shifted = crop_box(L, R, Ww, Hh)
    ep_src = ellipse_params(L, R)
    ep_crop = ellipse_params(L, R, box)
    # eye drift over the window (IED units) and eyes inside the box in the window frames
    drift, inside = [], []
    for k in fr[1:]:
        if k in eyes:
            mk = (eyes[k][0] + eyes[k][1]) / 2
            drift.append(float(np.linalg.norm(mk - mid) / ied))
            inside.append(bool(box[0] <= mk[0] < box[0] + box[2] and box[1] <= mk[1] < box[1] + box[2]))
    rec.update(a=a0, frames=fr, ied=ied, eye_angle_deg=float(np.degrees(np.arctan2(u[1], u[0]))), box=list(box), box_shifted=shifted,
               scale=RES / float(box[2]), ellipse_src=ep_src, ellipse_crop=ep_crop,
               eyes_crop=[((L - box[:2]) * RES / box[2]).tolist(), ((R - box[:2]) * RES / box[2]).tolist()],
               eye_drift_ied=drift, eye_inside=inside, eyes_valid_window=[k in eyes for k in fr])
    # s estimate
    gs = {}
    for k in sorted(need):
        gs[k] = cv2.cvtColor(frames_bgr[k], cv2.COLOR_BGR2GRAY)
    g0 = gs[fr[0]]
    m_face = ellipse_mask(ep_src, g0.shape[0], g0.shape[1]).astype(np.uint8)
    p0 = cv2.goodFeaturesToTrack(g0, maxCorners=500, qualityLevel=0.005, minDistance=6, mask=m_face, blockSize=7)
    p0 = np.zeros((0, 2)) if p0 is None else p0.reshape(-1, 2).astype(np.float64)
    tracks = {k: lk_track(g0, gs[k], p0, 0.5) for k in fr[1:] + aux} if len(p0) >= 8 else {}
    for fmul, tag in ((1.0, ""), (0.8, "_f080"), (1.25, "_f125")):
        e = s_from_tracks(p0, tracks, fr[-1], F_ASSUMED * fmul, Ww, Hh, box) if tracks else dict(s=float("nan"))
        if tag == "":
            rec.update({(k if k in ("s", "s_alt") else "h_" + k): v for k, v in e.items()})
        else:
            rec["s" + tag] = e["s"]
    rec["n_corners"] = int(len(p0))
    # per-pair s (frame a -> each window frame), as a motion profile
    rec["s_pairs"] = [s_from_tracks(p0, {k: tracks[k]}, k, F_ASSUMED, Ww, Hh, box)["s"] if tracks else float("nan") for k in fr[1:]]
    # sheet check
    rec["sheet"] = sheet_check(gs, fr, ep_src, box)
    rec["bin"] = s_bin(rec["s"]) if np.isfinite(rec["s"]) else -1
    if write:
        dd = os.path.join(out_root, "sq", win)
        os.makedirs(dd, exist_ok=True)
        x0, y0, s = box
        for kk, k in enumerate(fr):
            im = cv2.resize(frames_bgr[k][y0:y0 + s, x0:x0 + s], (RES, RES), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(dd, f"{kk:02d}.png"), im)
        json.dump(rec, open(os.path.join(dd, "meta.json"), "w"), default=float)
        rec["seq_dir"] = f"{remote_root}/sq/{win}"
    return rec


def cmd_select(a):
    import glob
    from multiprocessing import Pool
    files = {int(x) for x in a.files.split(",")}
    vids = sorted(glob.glob(os.path.join(a.vid, "*.avi")))
    vids = [v for v in vids if parse_name(os.path.splitext(os.path.basename(v))[0])["file"] in files]
    if a.users:
        us = {int(x) for x in a.users.split(",")}
        vids = [v for v in vids if parse_name(os.path.splitext(os.path.basename(v))[0])["user"] in us]
    os.makedirs(a.out, exist_ok=True)
    jobs = [(v, a.out, a.remote_root, a.set, not a.no_write) for v in vids]
    with Pool(a.procs) as pool:
        recs = pool.map(process_video, jobs, chunksize=2)
    keep = [r for r in recs if "drop" not in r]
    drops = [r for r in recs if "drop" in r]
    json.dump(dict(set=a.set, f=F_ASSUMED, m_side=M_SIDE, off_down=OFF_DOWN, mask=[MASK_C, MASK_A, MASK_B], a_max=A_MAX, bins=[list(b) for b in BINS],
                   n_videos=len(vids), windows=keep, dropped=drops), open(os.path.join(a.out, "windows.json"), "w"), indent=1, default=float)
    os.makedirs(os.path.join(a.out, "lists"), exist_ok=True)
    if not a.no_write:
        for nm, cl in (("primary", ("real", "print")), ("replay", ("replay",))):
            lst = [r["seq_dir"] for r in keep if r["cls"] in cl]
            if lst:
                open(os.path.join(a.out, "lists", f"{a.set}_{nm}.txt"), "w").write("\n".join(lst) + "\n")
    summarize(keep, drops, len(vids))


def summarize(keep, drops, n_vid):
    print(f"[select] videos {n_vid}; windows {len(keep)}; dropped {len(drops)}: " +
          ", ".join(f"{k} {sum(1 for r in drops if r['drop'] == k)}" for k in sorted({r['drop'] for r in drops})))
    for cl in ("real", "print", "replay"):
        rr = [r for r in keep if r["cls"] == cl]
        if not rr:
            continue
        s = np.array([r["s"] for r in rr], float)
        print(f"  {cl:6s} n {len(rr):4d} users {len({r['user'] for r in rr}):2d} | s median {np.nanmedian(s):.4f} p10 {np.nanpercentile(s, 10):.4f} "
              f"p90 {np.nanpercentile(s, 90):.4f} nan {int(np.isnan(s).sum())} | bins " +
              " ".join(f"{sum(1 for r in rr if r['bin'] == b)}" for b in range(len(BINS))) +
              f" | IED median {np.median([r['ied'] for r in rr]):.0f} px, crop side median {np.median([r['box'][2] for r in rr]):.0f}, "
              f"shifted {sum(r['box_shifted'] for r in rr)}, a>0 {sum(r['a'] > 0 for r in rr)}")


def sheet_class(sh):
    """crossing: the ring of the crop (outside the face ellipse) moves off the face homography (>= 10 % and >= face + 10 pt);
    verified: not crossing and >= 10 % of the frame outside the crop does (independent motion visible, the crop is not part of
    it); undetermined: no independent motion visible anywhere (sheet fills the frame, or relative motion < 2 px)."""
    if not sh or not sh.get("ok") or not np.isfinite(sh.get("out_ring", np.nan)) or not np.isfinite(sh.get("out_face", np.nan)):
        return "n/a"
    if sh["out_ring"] >= 0.10 and sh["out_ring"] >= sh["out_face"] + 0.10:
        return "crossing"
    if np.isfinite(sh.get("out_outside", np.nan)) and sh["out_outside"] >= 0.10:
        return "verified"
    return "undetermined"


def cmd_report(a):
    """Selection statistics of a windows.json (no model output): s, eye drift, crop, sheet check, per class."""
    J = json.load(open(os.path.join(a.win, "windows.json")))
    keep, drops = J["windows"], J["dropped"]
    summarize(keep, drops, J["n_videos"])
    q = lambda v, p: float(np.nanpercentile(np.asarray(v, float), p)) if len(v) else float("nan")
    out = {}
    for cl in ("real", "print", "replay"):
        rr = [r for r in keep if r["cls"] == cl]
        if not rr:
            continue
        sc = [sheet_class(r["sheet"]) for r in rr]
        o = dict(n=len(rr), users=len({r["user"] for r in rr}),
                 s_q=[q([r["s"] for r in rr], p) for p in (10, 25, 50, 75, 90)], bins=[sum(r["bin"] == b for r in rr) for b in range(len(BINS))],
                 s_nan=sum(not np.isfinite(r["s"]) for r in rr), s_fallback=sum(r.get("h_n_sol", 1) == 0 for r in rr),
                 bins_f080=[sum(s_bin(r["s_f080"]) == b for r in rr if np.isfinite(r["s_f080"])) for b in range(len(BINS))],
                 bins_f125=[sum(s_bin(r["s_f125"]) == b for r in rr if np.isfinite(r["s_f125"])) for b in range(len(BINS))],
                 h_rmse_med=q([r.get("h_rmse") for r in rr], 50), h_inl_med=q([r.get("h_inl") for r in rr], 50), corners_med=q([r["n_corners"] for r in rr], 50),
                 disp_med_px=q([r.get("h_disp_med") for r in rr], 50), rot_deg_med=q([r.get("h_rot_deg") for r in rr], 50),
                 drift_max_ied_med=q([max(r["eye_drift_ied"]) if r["eye_drift_ied"] else np.nan for r in rr], 50),
                 drift_max_ied_p90=q([max(r["eye_drift_ied"]) if r["eye_drift_ied"] else np.nan for r in rr], 90),
                 eyes_left_box=sum(not all(r["eye_inside"]) for r in rr), ied_q=[q([r["ied"] for r in rr], p) for p in (10, 50, 90)],
                 side_q=[q([r["box"][2] for r in rr], p) for p in (10, 50, 90)], shifted=sum(r["box_shifted"] for r in rr), a_gt0=sum(r["a"] > 0 for r in rr),
                 fps=sorted({round(r["fps"]) for r in rr}), n_frames_q=[q([r["n_frames"] for r in rr], p) for p in (0, 50, 100)],
                 frames_eq_eyerows=sum(r["n_frames"] == r["n_eye_rows"] for r in rr), orientation_meta=sorted({r["orientation_meta"] for r in rr}),
                 sheet={k: sc.count(k) for k in ("verified", "undetermined", "crossing", "n/a")},
                 out_face_med=q([r["sheet"].get("out_face") for r in rr if r["sheet"].get("ok")], 50),
                 out_ring_med=q([r["sheet"].get("out_ring") for r in rr if r["sheet"].get("ok")], 50),
                 out_ring_p90=q([r["sheet"].get("out_ring") for r in rr if r["sheet"].get("ok")], 90),
                 out_outside_med=q([r["sheet"].get("out_outside") for r in rr if r["sheet"].get("ok")], 50))
        out[cl] = o
        print(f"\n{cl}: " + json.dumps(o, default=float))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selftest"); p.add_argument("--out", required=True); p.add_argument("--reps", type=int, default=40)
    p = sub.add_parser("select"); p.add_argument("--vid", required=True); p.add_argument("--set", required=True, choices=["dev", "test"])
    p.add_argument("--out", required=True); p.add_argument("--remote_root", required=True); p.add_argument("--procs", type=int, default=8)
    p.add_argument("--files", default="1,2,3,4,5"); p.add_argument("--users", default=None, help="comma list (development subsets)")
    p.add_argument("--no_write", action="store_true", help="statistics only, no frames")
    p = sub.add_parser("report"); p.add_argument("--win", required=True); p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"selftest": cmd_selftest, "select": cmd_select, "report": cmd_report}[a.cmd](a)
