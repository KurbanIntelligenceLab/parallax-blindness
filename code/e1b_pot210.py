"""E1b: POT-210 (Liang et al., ICRA 2018) real phone videos of flat pictures -> 4-frame windows for the frozen RBA-select rule.

Data: per object Vxx.zip (7 AVI clips, 1280x720, 501 frames, iPhone 5S) and annotation.zip (4 GT corners of the planar target on
frame 0 and every odd frame; flags 0 normal / 1 occluded / 2 out of view / 3 blurred). Motion types (suffix _1 .. _7, checked against
the flags): 1 scale change, 2 rotation, 3 perspective distortion, 4 motion blur, 5 occlusion, 6 out of view, 7 unconstrained.
Nothing here runs a model; selection uses the GT corners only. Untrusted data: run with `python -I`, data paths as arguments.

  python -I e1b_pot210.py focal    --ann DIR --out focal.json                 focal of the iPhone 5S video from rectangle corners
  python -I e1b_pot210.py selftest --f F --out selftest.json                  s estimator on synthetic homographies with known s
  python -I e1b_pot210.py select   --ann DIR --f F --out DIR                  windows (coverage + s bins + caps) -> windows.json
  python -I e1b_pot210.py extract  --vid DIR --sel DIR --remote_root DIR      frames -> sq/<win>/00..03.png, meta.json, lists/sq.txt

Window: frames f0, f0+k, f0+2k, f0+3k (f0 odd, k even <= KMAX: all annotated), all flags 0, the GT quad contains the 518 centre
square crop of the 1280x720 frame (x 280..1000, y 0..720) grown by MARGIN px in all 4 frames (so no pixel of the crop is off the
target). s = |C_3 - C_0| / median depth of the crop in frame 0 (the twins' s), from the frame 0 -> 3 GT homography decomposed with
an assumed K (principal point at the frame centre); of the two physically valid decompositions the one whose plane normal agrees
with the decompositions of all annotated frames inside the window is kept.
"""
import argparse, json, os, sys, zlib
import numpy as np

W, H = 1280, 720
CROP = (280.0, 0.0, 720.0)                    # x0, y0, side of the centre square (ingest_captures.square_crop on 1280x720)
MARGIN = 16.0                                 # px of the source frame (11.5 px of the 518 crop, 2.2 % of its side)
KMAX = 40                                     # frame step; window span 3k <= 120 frames = 4 s at 30 fps
TYPES_KEEP = {1: "scale", 3: "perspective", 7: "unconstrained"}
BINS = [(0.0, 0.02), (0.02, 0.04), (0.04, 0.10), (0.10, 0.30)]
CAP_CLIP_BIN = 3                              # windows per (clip, s bin), non-overlapping in time
SEED = 0

# Picture objects (posters, paintings, maps, ads) and content labels, decided from the one frame on the dataset page (Vxx_1 frame,
# 25 Oct, before any model run). Excluded (traffic / regulatory / logo signs, not pictures): V03 Citibank, V04 SmokeFree, V08 Snap,
# V14 NoStopping, V15 WalkYourBike, V17 StopSign, V18 BusStop, V23 ShuttleStop, V28 OneWay.
# deep = depicts a deep 3D scene; objects = depicts objects / people (photo or render covering >= ~1/3 of the picture);
# flat = depicts flat content (map, text, flat graphics).
OBJECTS = {
    "V01": ("Lottery-1", "objects", "ad: cartoon bear and lottery tickets"),
    "V02": ("Lottery-2", "deep", "banner: illustrated city skyline"),
    "V05": ("Snack", "flat", "ad: large SNACK lettering, small cup on a wave graphic"),
    "V06": ("Poster-1", "flat", "poster: text, small drawn bottles"),
    "V07": ("Pizza", "objects", "ad: photo of a pizza"),
    "V09": ("Melts", "objects", "ad: sandwich photo and large price text"),
    "V10": ("Pretzel", "objects", "menu board: pretzel and drink photos"),
    "V11": ("Poster-2", "flat", "fence sign: text only"),
    "V12": ("Painting-1", "deep", "painting: city panorama (Jerusalem)"),
    "V13": ("Painting-2", "deep", "painting: Taj Mahal with garden and pool in perspective"),
    "V16": ("Map-1", "flat", "map board (rally point)"),
    "V19": ("Map-2", "flat", "floor-plan map"),
    "V20": ("Map-3", "flat", "campus map"),
    "V21": ("Fruit", "objects", "ad: photo of a fruit platter"),
    "V22": ("Amish", "flat", "ad: text, small buggy drawing"),
    "V24": ("IndegoStation", "flat", "info panel with a city map"),
    "V25": ("Woman", "objects", "ad: portrait photo of a woman"),
    "V26": ("Sunoco", "flat", "ad: illustrated map of North America, small car"),
    "V27": ("Coke", "objects", "ad: photo of two people and a bottle"),
    "V29": ("Sundae", "objects", "ad: photos of sundae cups"),
    "V30": ("Burger", "objects", "ad: photos of burgers"),
}


def K_of(f):
    return np.array([[f, 0, W / 2.0], [0, f, H / 2.0], [0, 0, 1.0]])


# ----------------------------------------------------------------------------------------------------------------- GT loading

def load_clip(ann, vid, typ):
    """Corners [501, 4, 2], annotated mask [501], flags [501] of clip vid_typ."""
    p = np.loadtxt(os.path.join(ann, f"{vid}_{typ}_gt_points.txt")).reshape(-1, 4, 2)
    fl = np.loadtxt(os.path.join(ann, f"{vid}_{typ}_flag.txt")).astype(int).reshape(-1)
    ok = np.abs(p).sum((1, 2)) > 0
    return p, ok, fl


def homog4(src, dst):
    """Homography x_dst ~ H x_src from 4 (or more) point pairs (normalised DLT, float64)."""
    def norm(P):
        c = P.mean(0); s = np.sqrt(2) / np.mean(np.linalg.norm(P - c, axis=1))
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    Ts, Td = norm(src), norm(dst)
    a = (Ts @ np.c_[src, np.ones(len(src))].T).T; b = (Td @ np.c_[dst, np.ones(len(dst))].T).T
    A = []
    for (x, y, _), (u, v, _) in zip(a, b):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u]); A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    Hn = np.linalg.svd(np.asarray(A))[2][-1].reshape(3, 3)
    Hm = np.linalg.inv(Td) @ Hn @ Ts
    return Hm / Hm[2, 2]


# ----------------------------------------------------------------------------------------------------------------- s estimator

def crop_rays(f, n=15, box=None):
    """K^-1 x for an n x n grid over the crop box (x0, y0, side; default the centre square)."""
    x0, y0, s = CROP if box is None else box
    g = (np.arange(n) + 0.5) / n
    xx, yy = np.meshgrid(x0 + g * s, y0 + g * s)
    pts = np.c_[xx.ravel(), yy.ravel(), np.ones(n * n)]
    return (np.linalg.inv(K_of(f)) @ pts.T).T


def decomp(Hm, f, pts0, ptsk):
    """Physically valid decompositions (R, t/d, n) of Hm with K(f): plane in front of both cameras at the reference points."""
    import cv2
    K = K_of(f)
    num, Rs, ts, ns = cv2.decomposeHomographyMat(Hm, K)
    m0 = (np.linalg.inv(K) @ np.c_[pts0, np.ones(len(pts0))].T).T
    out = []
    for R, t, n in zip(Rs, ts, ns):
        n = n.ravel(); t = t.ravel()
        d0 = m0 @ n                                     # 1 / depth in camera 0 (plane n.X = 1)
        if np.any(d0 <= 0):
            continue
        X0 = m0 / d0[:, None]
        Xk = (R @ X0.T).T + t
        if np.any(Xk[:, 2] <= 0):
            continue
        out.append((R, t, n))
    return out


def s_of(t, n, rays):
    z = 1.0 / (rays @ n)
    return float(np.linalg.norm(t) / np.median(z)) if np.all(z > 0) else float("nan")


_CACHE = {}


def decomp_c(P, i, j, f):
    """decomp of the GT homography frame i -> j, cached per (id(P), i, j, f) (selection reuses pairs across windows)."""
    key = (id(P), i, j, round(f, 3))
    if key not in _CACHE:
        _CACHE[key] = decomp(homog4(P[i], P[j]), f, P[i], P[j])
    return _CACHE[key]


def s_estimate(P, frames, f, aux=(), box=None):
    """s of a window from GT corners P[frame] (frames = 4 window frames; aux = other annotated frames inside the window used to pick
    the decomposition). Returns dict(s, s_alt, n_sol, ang_margin, rot_deg, t_dir_z)."""
    rays = crop_rays(f, box=box)
    f0, f3 = frames[0], frames[-1]
    sols = decomp_c(P, f0, f3, f)
    if not sols:
        return dict(s=float("nan"), s_alt=float("nan"), n_sol=0, ang_margin=float("nan"), rot_deg=float("nan"), t_dir_z=float("nan"))
    others = [k for k in list(frames[1:-1]) + list(aux) if k not in (f0, f3)]
    votes = []
    for R, t, n in sols:
        tot = 0.0
        for k in others:
            sk = decomp_c(P, f0, k, f)
            if sk:
                tot += min(np.degrees(np.arccos(np.clip(abs(n @ nk), -1, 1))) for _, _, nk in sk)
        votes.append(tot / max(len(others), 1))
    order = np.argsort(votes)
    R, t, n = sols[order[0]]
    s = s_of(t, n, rays)
    s_alt = s_of(sols[order[1]][1], sols[order[1]][2], rays) if len(sols) > 1 else s
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return dict(s=s, s_alt=s_alt, n_sol=len(sols), ang_margin=float(votes[order[1]] - votes[order[0]]) if len(sols) > 1 else float("inf"),
                rot_deg=ang, t_dir_z=float(abs(t[2]) / max(np.linalg.norm(t), 1e-12)))


def s_bin(s):
    for i, (a, b) in enumerate(BINS):
        if a <= s < b or (i == len(BINS) - 1 and s == b):
            return i
    return -1


# ----------------------------------------------------------------------------------------------------------------- focal from rectangles

def focal_from_quad(q):
    """f from the orthogonality of the two vanishing points of a rectangle's image (principal point at the centre); NaN if a side
    pair is near parallel (vanishing point beyond 6 frame widths) or the solution is imaginary."""
    c = np.array([W / 2.0, H / 2.0])
    h = np.c_[q, np.ones(4)]
    l = lambda a, b: np.cross(h[a], h[b])
    v1 = np.cross(l(0, 1), l(3, 2)); v2 = np.cross(l(0, 3), l(1, 2))
    if abs(v1[2]) < 1e-12 or abs(v2[2]) < 1e-12:
        return float("nan")
    v1 = v1[:2] / v1[2]; v2 = v2[:2] / v2[2]
    if np.linalg.norm(v1 - c) > 6 * W or np.linalg.norm(v2 - c) > 6 * W:
        return float("nan")
    f2 = -float((v1 - c) @ (v2 - c))
    return float(np.sqrt(f2)) if f2 > 0 else float("nan")


def cmd_focal(a):
    rows = {}
    allf = []
    for vid in sorted(OBJECTS):
        fs = []
        for typ in (1, 3, 7):
            P, ok, fl = load_clip(a.ann, vid, typ)
            for i in np.nonzero(ok & (fl == 0))[0]:
                fq = focal_from_quad(P[i])
                if np.isfinite(fq):
                    fs.append(fq)
        rows[vid] = dict(n=len(fs), median=float(np.median(fs)) if fs else None,
                         q25=float(np.percentile(fs, 25)) if fs else None, q75=float(np.percentile(fs, 75)) if fs else None)
        allf += fs
        print(f"{vid} {OBJECTS[vid][0]:14s} n {len(fs):4d}  f median {rows[vid]['median'] or float('nan'):7.0f}  IQR "
              f"[{rows[vid]['q25'] or float('nan'):.0f}, {rows[vid]['q75'] or float('nan'):.0f}]")
    med_obj = [r["median"] for r in rows.values() if r["n"] >= 30]
    out = dict(per_object=rows, n_frames=len(allf), median_frames=float(np.median(allf)), q25=float(np.percentile(allf, 25)),
               q75=float(np.percentile(allf, 75)), median_of_object_medians=float(np.median(med_obj)), n_objects=len(med_obj),
               note="vanishing-point orthogonality of the GT quad (rectangle corners), principal point at the centre, types 1/3/7, flag 0")
    print(f"ALL frames {len(allf)}: median {out['median_frames']:.0f} IQR [{out['q25']:.0f}, {out['q75']:.0f}]; "
          f"median of {len(med_obj)} object medians {out['median_of_object_medians']:.0f}")
    json.dump(out, open(a.out, "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------- synthetic check

def rotvec(w):
    import cv2
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


def synth_case(rng, f, s_true, motion, noise, target="cover"):
    """Random plane + camera path with known s; returns noisy corners at frames 0..3 and the true s."""
    tilt = np.radians(rng.uniform(0, 40)); az = rng.uniform(0, 2 * np.pi)
    n = np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])        # plane n.X = 1 (camera 0)
    K = K_of(f); Ki = np.linalg.inv(K)
    if target == "cover":
        img = np.array([[-150, -120], [W + 150, -120], [W + 150, H + 120], [-150, H + 120]], float)
    else:
        img = np.array([[240, 60], [1040, 60], [1040, 660], [240, 660]], float)
    m = (Ki @ np.c_[img, np.ones(4)].T).T
    X = m / (m @ n)[:, None]                                                            # 3D corners on the plane
    rays = crop_rays(f, 25)
    zmed = float(np.median(1.0 / (rays @ n)))
    b = s_true * zmed
    if motion == "lateral":
        d = np.r_[rng.normal(size=2), 0.0]
    elif motion == "forward":
        d = np.array([0.0, 0.0, rng.choice([-1, 1])]) + np.r_[rng.normal(scale=0.2, size=2), 0]
    else:
        d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    if motion == "orbit":                                                               # translate and turn to keep the target centred
        d = np.r_[rng.normal(size=2), 0.0]; d /= np.linalg.norm(d)
    w_rand = rng.normal(size=3); w_rand *= np.radians(rng.uniform(0, 6)) / np.linalg.norm(w_rand)
    P = []
    for k in range(4):
        C = (k / 3.0) * b * d
        if motion == "orbit":                                                           # look-at the target centre (0, 0, zmed)
            zc = np.array([0.0, 0.0, zmed]) - C; zc /= np.linalg.norm(zc)
            xc = np.cross([0.0, 1.0, 0.0], zc); xc /= np.linalg.norm(xc)
            R = np.stack([xc, np.cross(zc, xc), zc]) @ rotvec(0.3 * (k / 3.0) * w_rand)
        else:
            R = rotvec((k / 3.0) * w_rand)
        Xc = (R @ (X - C).T).T
        x = (K @ Xc.T).T
        P.append(x[:, :2] / x[:, 2:] + rng.normal(scale=noise, size=(4, 2)))
    return np.array(P), s_true


def cmd_selftest(a):
    rng = np.random.default_rng(SEED)
    res = []
    levels = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.15, 0.25]
    for target in ("cover", "inner"):
        for motion in ("lateral", "forward", "random", "orbit"):
            for noise in (0.0, 1.0, 2.0, 4.0):
                for fmul in (1.0, 0.8, 1.25):
                    for s_true in levels:
                        for rep in range(a.reps):
                            P, _ = synth_case(rng, a.f, s_true, motion, noise, target)
                            _CACHE.clear()
                            e = s_estimate({0: P[0], 1: P[1], 2: P[2], 3: P[3]}, [0, 1, 2, 3], a.f * fmul)
                            res.append(dict(target=target, motion=motion, noise=noise, fmul=fmul, s_true=s_true, **e))
    import collections
    summ = collections.OrderedDict()
    print("target motion noise fmul | per s_true: median s_est/s_true, % same bin (bins 0.02/0.04/0.10/0.30)")
    for key in sorted({(r["target"], r["motion"], r["noise"], r["fmul"]) for r in res}, key=lambda k: (k[0], k[1], k[2], -abs(k[3] - 1))):
        rr = [r for r in res if (r["target"], r["motion"], r["noise"], r["fmul"]) == key]
        line = []
        cell = {}
        for s_true in levels:
            q = [r for r in rr if r["s_true"] == s_true and np.isfinite(r["s"])]
            ratio = np.median([r["s"] / s_true for r in q]) if q else float("nan")
            same = np.mean([s_bin(r["s"]) == s_bin(s_true) for r in q]) if q else float("nan")
            cell[str(s_true)] = dict(n=len(q), median_ratio=float(ratio), same_bin=float(same),
                                     q10=float(np.percentile([r["s"] / s_true for r in q], 10)) if q else None,
                                     q90=float(np.percentile([r["s"] / s_true for r in q], 90)) if q else None)
            line.append(f"{ratio:4.2f}/{100 * same:3.0f}")
        hi = [r for r in rr if r["s_true"] >= 0.05 and np.isfinite(r["s"])]
        lo = [r for r in rr if r["s_true"] < 0.04 and np.isfinite(r["s"])]
        cell["ge04_est_ge04"] = float(np.mean([r["s"] >= 0.04 for r in hi])) if hi else None
        cell["lt04_est_ge04"] = float(np.mean([r["s"] >= 0.04 for r in lo])) if lo else None
        summ["|".join(map(str, key))] = cell
        print(f"{key[0]:5s} {key[1]:8s} {key[2]:.0f} {key[3]:.2f} | " + "  ".join(line) +
              f" | true>=.05 -> est>=.04 {100 * (cell['ge04_est_ge04'] or 0):3.0f}%  true<.04 -> est>=.04 {100 * (cell['lt04_est_ge04'] or 0):3.0f}%")
    json.dump(dict(f=a.f, reps=a.reps, levels=levels, summary=summ), open(a.out, "w"), indent=1)


def cmd_noise(a):
    """GT corner jitter: robust std of the second difference over consecutive annotated frames / sqrt(6) (an upper bound on the
    annotation noise, hand shake included)."""
    out = {}
    allv = []
    for vid in sorted(OBJECTS):
        for typ in TYPES_KEEP:
            P, ok, fl = load_clip(a.ann, vid, typ)
            idx = [i for i in range(1, 501, 2) if ok[i] and fl[i] == 0]
            idx = [i for i in idx if i - 2 in idx and i + 2 in idx]
            d2 = np.array([P[i + 2] - 2 * P[i] + P[i - 2] for i in idx]).reshape(-1)
            if len(d2):
                sig = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)
                out[f"{vid}_{typ}"] = float(sig); allv.append(sig)
    print(f"GT corner jitter sigma (px, upper bound): median {np.median(allv):.2f}, IQR [{np.percentile(allv, 25):.2f}, {np.percentile(allv, 75):.2f}], max {np.max(allv):.2f}")
    json.dump(dict(per_clip=out, median=float(np.median(allv)), q25=float(np.percentile(allv, 25)), q75=float(np.percentile(allv, 75))), open(a.out, "w"), indent=1)


# ----------------------------------------------------------------------------------------------------------------- window selection

def inside_convex(q, pts):
    """All pts inside the convex quad q (either orientation)."""
    sgn = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        cr = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
        sgn.append(cr)
    sgn = np.array(sgn)
    return bool(np.all(sgn > 0) or np.all(sgn < 0))


def crop_corners(margin):
    x0, y0, s = CROP
    return np.array([[x0 - margin, y0 - margin], [x0 + s + margin, y0 - margin], [x0 + s + margin, y0 + s + margin], [x0 - margin, y0 + s + margin]])


def cover_margin(q):
    """Largest margin m (px, 0..64 step 2) such that the crop grown by m lies inside q; -1 if the crop itself is not covered."""
    if not inside_convex(q, crop_corners(0)):
        return -1.0
    m = 0.0
    while m < 64 and inside_convex(q, crop_corners(m + 2)):
        m += 2
    return m


SC = 0.5                                      # raster scale for the target-crop search


def target_mask(q, margin=MARGIN):
    """Pixels (at scale SC) inside the quad by at least margin px and inside the frame."""
    import cv2
    m = np.zeros((int(H * SC), int(W * SC)), np.uint8)
    cv2.fillPoly(m, [np.round(q * SC).astype(np.int32)], 1)
    r = int(np.ceil(margin * SC))
    if r > 0:
        m = cv2.erode(m, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    return m


def target_box(masks):
    """Largest axis-aligned square inside the intersection of the masks (and the frame); ties -> nearest the frame centre.
    Returns (x0, y0, side) in source px."""
    import cv2
    m = masks[0].copy()
    for x in masks[1:]:
        m &= x
    mp = np.pad(m, 1)
    d = cv2.distanceTransform(mp, cv2.DIST_C, 3)[1:-1, 1:-1]       # chessboard distance to the outside
    dm = d.max()
    if dm < 1:
        return (0.0, 0.0, 0.0)
    ys, xs = np.nonzero(d == dm)
    c = np.array([W * SC / 2, H * SC / 2])
    j = int(np.argmin((xs - c[0]) ** 2 + (ys - c[1]) ** 2))
    side = (2 * dm - 1) / SC
    cx, cy = (xs[j] + 0.5) / SC, (ys[j] + 0.5) / SC
    return (float(cx - side / 2), float(cy - side / 2), float(side))


def cmd_select(a):
    fmul = [1.0, 0.8, 1.25]
    cands = []
    n_cov_frames = {}
    for vid in sorted(OBJECTS):
        for typ in TYPES_KEEP:
            P, ok, fl = load_clip(a.ann, vid, typ)
            _CACHE.clear()
            good = ok & (fl == 0)
            if a.crop == "centre":
                cov = {i: inside_convex(P[i], crop_corners(MARGIN)) for i in range(501) if good[i]}
            else:
                tm = {i: target_mask(P[i]) for i in range(501) if good[i]}
                cov = {i: target_box([tm[i]])[2] >= a.min_side for i in tm}
            n_cov_frames[f"{vid}_{typ}"] = int(sum(cov.values()))
            for f0 in range(1, 501, 2):
                for k in range(2, KMAX + 1, 2):
                    fr = [f0 + j * k for j in range(4)]
                    if fr[-1] > 500 or not all(good[i] for i in fr) or not all(cov.get(i, False) for i in fr):
                        continue
                    if a.crop == "centre":
                        box = CROP
                    else:
                        box = target_box([tm[i] for i in fr])
                        if box[2] < a.min_side:
                            continue
                    aux = [i for i in range(f0 + 2, fr[-1], 2) if good[i] and i not in fr]
                    aux = aux[:: max(1, len(aux) // 8)]                       # at most ~8 extra frames for the normal vote
                    est = {m: s_estimate(P, fr, a.f * m, aux, box=box) for m in fmul}
                    cands.append(dict(vid=vid, typ=typ, f0=f0, k=k, frames=fr, s=est[1.0]["s"], s_alt=est[1.0]["s_alt"],
                                      s_f080=est[0.8]["s"], s_f125=est[1.25]["s"], n_sol=est[1.0]["n_sol"], ang_margin=est[1.0]["ang_margin"],
                                      rot_deg=est[1.0]["rot_deg"], t_dir_z=est[1.0]["t_dir_z"],
                                      box=[float(v) for v in box], pp_offset=float(np.hypot(box[0] + box[2] / 2 - W / 2, box[1] + box[2] / 2 - H / 2)),
                                      cover_min=float(min(cover_margin(P[i]) for i in fr)) if a.crop == "centre" else float("nan")))
    print(f"[select] crop {a.crop} (min side {a.min_side:.0f} px if target); candidate windows (margin {MARGIN:.0f} px, flags 0): {len(cands)}")
    # selection: per (clip, s bin) up to CAP_CLIP_BIN windows with disjoint frame spans, seeded random order
    sel = []
    for key in sorted({(c["vid"], c["typ"]) for c in cands}):
        cc = [c for c in cands if (c["vid"], c["typ"]) == key and np.isfinite(c["s"])]
        rng = np.random.default_rng(zlib.crc32(f"{key[0]}_{key[1]}_{SEED}".encode()))
        for b in range(len(BINS)):
            pool = [c for c in cc if s_bin(c["s"]) == b]
            rng.shuffle(pool)
            taken = []
            for c in pool:
                if len(taken) >= CAP_CLIP_BIN:
                    break
                if all(c["frames"][-1] < t["frames"][0] or c["frames"][0] > t["frames"][-1] for t in taken):
                    taken.append(c)
            for c in taken:
                c["bin"] = b
            sel += taken
    for c in sel:
        c["win"] = f"{c['vid']}_{c['typ']}_f{c['f0']:03d}_k{c['k']:02d}"
        c["name"], c["label"], c["content"] = OBJECTS[c["vid"]]
        c["motion"] = TYPES_KEEP[c["typ"]]
        c["bin_f080"], c["bin_f125"] = s_bin(c["s_f080"]), s_bin(c["s_f125"])
        c["scale"] = 518.0 / c["box"][2]                                  # resize factor of the crop (source px -> 518)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(f=a.f, crop=a.crop, min_side=a.min_side, margin=MARGIN, kmax=KMAX, bins=BINS, cap_clip_bin=CAP_CLIP_BIN, types=TYPES_KEEP, n_candidates=len(cands),
                   covered_frames=n_cov_frames, windows=sel), open(os.path.join(a.out, "windows.json"), "w"), indent=1, default=float)
    # candidate summary (all, before caps) for the record
    cs = {}
    for c in cands:
        if np.isfinite(c["s"]):
            cs.setdefault(f"{c['vid']}_{c['typ']}", [0, 0, 0, 0, 0])[s_bin(c["s"]) if s_bin(c["s"]) >= 0 else 4] += 1
    json.dump(cs, open(os.path.join(a.out, "candidates_by_clip.json"), "w"), indent=1)
    print_counts(sel)


def print_counts(sel):
    labs = ["deep", "objects", "flat"]
    print("\nselected windows by content label x s bin (objects with >= 1 window in parentheses)")
    print("label     | " + " | ".join(f"{a:.2f}-{b:.2f}" for a, b in BINS) + " | all")
    for lab in labs:
        row = []
        for b in range(len(BINS)):
            w = [c for c in sel if c["label"] == lab and c["bin"] == b]
            row.append(f"{len(w):3d} ({len({c['vid'] for c in w})})")
        w = [c for c in sel if c["label"] == lab]
        print(f"{lab:9s} | " + " | ".join(row) + f" | {len(w)} ({len({c['vid'] for c in w})})")
    print("\nby motion type x s bin")
    for t in TYPES_KEEP.values():
        print(f"{t:13s} " + " ".join(f"{sum(1 for c in sel if c['motion'] == t and c['bin'] == b):4d}" for b in range(len(BINS))))
    print("\nby object: " + ", ".join(f"{v} {sum(1 for c in sel if c['vid'] == v)}" for v in sorted(OBJECTS)))
    agree = np.mean([(c["bin_f080"] == c["bin"]) and (c["bin_f125"] == c["bin"]) for c in sel]) if sel else float("nan")
    print(f"\nfocal sensitivity: same bin at f x0.8 and x1.25 for {100 * agree:.0f}% of the selected windows")
    if sel:
        sd = np.array([c["box"][2] for c in sel]); po = np.array([c["pp_offset"] for c in sel])
        print(f"crop side px: median {np.median(sd):.0f} [{sd.min():.0f}, {sd.max():.0f}] (upsampling to 518: x{518 / np.median(sd):.2f}); "
              f"crop centre offset from the frame centre px: median {np.median(po):.0f}, max {po.max():.0f}")


# ----------------------------------------------------------------------------------------------------------------- frame extraction

def cmd_extract(a):
    import cv2
    sel = json.load(open(os.path.join(a.sel, "windows.json")))["windows"]
    if a.only:
        keep = set(open(a.only).read().split())
        sel = [c for c in sel if c["win"] in keep]
    out = a.sel
    os.makedirs(os.path.join(out, "lists"), exist_ok=True); os.makedirs(os.path.join(out, "qc"), exist_ok=True)
    by_clip = {}
    for c in sel:
        by_clip.setdefault((c["vid"], c["typ"]), []).append(c)
    lst = []
    for (vid, typ), cs in sorted(by_clip.items()):
        need = sorted({i for c in cs for i in c["frames"]})
        cap = cv2.VideoCapture(os.path.join(a.vid, vid, f"{vid}_{typ}.avi"))
        n_dec = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        got, i = {}, 0
        while True:
            okr, fr = cap.read()
            if not okr:
                break
            if i in need:
                got[i] = fr
            i += 1
        cap.release()
        assert all(j in got for j in need), f"{vid}_{typ}: decoded {i} frames, missing {[j for j in need if j not in got][:5]}"
        assert got[need[0]].shape[:2] == (H, W), got[need[0]].shape
        for c in cs:
            x0, y0, s = (int(round(v)) for v in c.get("box", CROP))
            d = os.path.join(out, "sq", c["win"])
            os.makedirs(d, exist_ok=True)
            ims = []
            for kk, j in enumerate(c["frames"]):
                im = cv2.resize(got[j][y0:y0 + s, x0:x0 + s], (518, 518), interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(d, f"{kk:02d}.png"), im); ims.append(im)
            json.dump({**c, "n_decoded": i, "n_meta": n_dec, "crop_box": [x0, y0, s]}, open(os.path.join(d, "meta.json"), "w"), default=float)
            cv2.imwrite(os.path.join(out, "qc", c["win"] + ".jpg"), np.concatenate([cv2.resize(im, (200, 200)) for im in ims], 1))
            lst.append(f"{a.remote_root}/sq/{c['win']}")
        print(f"  {vid}_{typ}: decoded {i} frames (meta {n_dec}); {len(cs)} windows")
    name = a.list_name or "sq.txt"
    open(os.path.join(out, "lists", name), "w").write("\n".join(lst) + "\n")
    print(f"[extract] {len(lst)} windows -> {out}/sq, list lists/{name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("focal"); p.add_argument("--ann", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("noise"); p.add_argument("--ann", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("selftest"); p.add_argument("--f", type=float, required=True); p.add_argument("--reps", type=int, default=40); p.add_argument("--out", required=True)
    p = sub.add_parser("select"); p.add_argument("--ann", required=True); p.add_argument("--f", type=float, required=True); p.add_argument("--out", required=True)
    p.add_argument("--crop", choices=["centre", "target"], default="centre", help="centre: 518 centre square; target: largest square inside all 4 GT quads")
    p.add_argument("--min_side", type=float, default=360.0, help="target crop: minimum side in source px")
    p = sub.add_parser("extract"); p.add_argument("--vid", required=True); p.add_argument("--sel", required=True); p.add_argument("--remote_root", required=True)
    p.add_argument("--only", default=None, help="file with window names to extract (smoke run)"); p.add_argument("--list_name", default=None)
    a = ap.parse_args()
    {"focal": cmd_focal, "noise": cmd_noise, "selftest": cmd_selftest, "select": cmd_select, "extract": cmd_extract}[a.cmd](a)
