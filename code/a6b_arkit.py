"""A6b: ARKitScenes TV / monitor rooms as real flat-region evidence for the frozen RBA-select rule.

ARKitScenes (Baruch et al., NeurIPS D&B 2021): iPad RGB-D scans of rooms with poses and 3D boxes (17 classes, one is tv_monitor). Licence:
Apple's custom research licence (non-commercial; "use constitutes acceptance", no form / account / click-through; repo LICENSE). Data:
the official open CDN (docs-assets.developer.apple.com), the same URLs download_data.py of github.com/apple/ARKitScenes uses.

  ann      all raw annotation JSONs (about 10 KB each) -> the scenes with a tv_monitor box (tv_scenes.json)
  fetch    for the chosen scenes: lowres_wide.traj, the intrinsics, and only the needed vga_wide PNGs, by HTTP range requests into the zip
           (remotezip), so a scene costs tens of MB instead of ~1 GB
  windows  4-frame windows where the TV face is visible at natural camera motion, both variants (sq: square crop centred on the TV, 518;
           ns: whole frame, 518 x 392), the per-frame planar-region mask (the box face of the screen) and the list files

Conventions (ARKitScenes threedod/benchmark_scripts/utils): .traj line = timestamp, axis-angle rotation and translation of the transform
world -> camera (the loader inverts it to a camera-to-world pose); camera frame x right, y down, z forward; box corners = R^T (+-l/2, +-h/2,
+-w/2) + centroid from obbAligned.normalizedAxes (3x3, row major), axesLengths, centroid, all in the world frame.
"""
import argparse, csv, json, os, re, sys, time
import numpy as np

BASE = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
MISSING_3DOD = {'47334522', '47334523', '42897421', '45261582', '47333152', '47333155', '48458535', '48018733', '47429677', '48458541', '42897848',
                '47895482', '47333960', '47430089', '42899148', '42897612', '42899153', '42446164', '48018149', '47332198', '47334515', '45663223',
                '45663226', '45663227'}


# ----------------------------------------------------------------------------- geometry

def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def read_traj(path):
    """-> timestamps [N], world-to-camera R [N,3,3], t [N,3] (the file's transform)."""
    ts, Rs, ts_ = [], [], []
    for line in open(path):
        tok = line.split()
        if len(tok) != 7:
            continue
        ts.append(float(tok[0])); Rs.append(rodrigues(np.array(tok[1:4], float))); ts_.append(np.array(tok[4:7], float))
    return np.array(ts), np.stack(Rs), np.stack(ts_)


def box_corners(box):
    """8 world corners of an obbAligned box (the loader's compute_box_3d) and its local axis lengths."""
    seg = box["segments"]["obbAligned"]
    R = np.array(seg["normalizedAxes"], float).reshape(3, 3)
    c = np.array(seg["centroid"], float).reshape(3)
    s = np.array(seg["axesLengths"], float).reshape(3)
    l, h, w = s / 2
    xs = np.array([l, l, -l, -l, l, l, -l, -l]); ys = np.array([h, -h, -h, h, h, -h, -h, h]); zs = np.array([w, w, w, w, -w, -w, -w, -w])
    return (R.T @ np.vstack([xs, ys, zs])).T + c, s, R, c


def screen_faces(box):
    """The two faces of the box perpendicular to its thinnest axis: [(corners 4x3, outward normal 3)] in world coordinates. The screen of a
    TV or monitor is the large face; the thinnest axis of the box is the screen's depth (its thickness, stand included)."""
    _, s, R, c = box_corners(box)
    ax = int(np.argmin(s))
    n = R[ax]                                                    # local axis ax expressed in world coordinates (R rows = axes)
    others = [i for i in range(3) if i != ax]
    half = s / 2
    faces = []
    for sign in (1.0, -1.0):
        cen = c + sign * n * half[ax]
        a, b = R[others[0]] * half[others[0]], R[others[1]] * half[others[1]]
        faces.append((np.stack([cen - a - b, cen + a - b, cen + a + b, cen - a + b]), sign * n))
    return faces


def project(Xw, R_w2c, t_w2c, K):
    Xc = Xw @ R_w2c.T + t_w2c
    z = Xc[:, 2]
    uv = np.stack([K[0, 0] * Xc[:, 0] / np.where(np.abs(z) < 1e-9, 1e-9, z) + K[0, 2], K[1, 1] * Xc[:, 1] / np.where(np.abs(z) < 1e-9, 1e-9, z) + K[1, 2]], 1)
    return uv, z


def poly_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clip_poly_to_rect(poly, x0, y0, x1, y1):
    """Sutherland-Hodgman clipping of a convex polygon to a rectangle; returns the clipped polygon (possibly empty)."""
    def clip(pts, inside, inter):
        out = []
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            if inside(a):
                out.append(a)
                if not inside(b):
                    out.append(inter(a, b))
            elif inside(b):
                out.append(inter(a, b))
        return out
    pts = [np.asarray(p, float) for p in poly]
    for ins, itr in (
        (lambda p: p[0] >= x0, lambda a, b: a + (b - a) * (x0 - a[0]) / (b[0] - a[0] + 1e-12)),
        (lambda p: p[0] <= x1, lambda a, b: a + (b - a) * (x1 - a[0]) / (b[0] - a[0] + 1e-12)),
        (lambda p: p[1] >= y0, lambda a, b: a + (b - a) * (y0 - a[1]) / (b[1] - a[1] + 1e-12)),
        (lambda p: p[1] <= y1, lambda a, b: a + (b - a) * (y1 - a[1]) / (b[1] - a[1] + 1e-12)),
    ):
        if not pts:
            break
        pts = clip(pts, ins, itr)
    return np.array(pts) if pts else np.zeros((0, 2))


# ----------------------------------------------------------------------------- ann

def norm_label(l):
    for d in (" ", "-", "/"):
        l = l.replace(d, "_")
    return l.lower()


def cmd_ann(a):
    import concurrent.futures as cf
    import requests
    rows = list(csv.DictReader(open(a.splits)))
    todo = [(str(int(float(r["video_id"]))), r["fold"]) for r in rows if str(int(float(r["video_id"]))) not in MISSING_3DOD]
    os.makedirs(a.out, exist_ok=True)

    def get(item):
        vid, fold = item
        p = os.path.join(a.out, f"{vid}.json")
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return vid, fold, "have"
        for t in range(4):
            try:
                r = requests.get(f"{BASE}/raw/{fold}/{vid}/{vid}_3dod_annotation.json", timeout=60)
                if r.status_code == 200:
                    open(p + ".tmp", "wb").write(r.content); os.rename(p + ".tmp", p)
                    return vid, fold, "ok"
                if r.status_code in (403, 404):
                    return vid, fold, f"http{r.status_code}"
            except Exception:
                pass
            time.sleep(2 ** t)
        return vid, fold, "fail"

    with cf.ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(get, todo))
    stat = {}
    for _, _, s in res:
        stat[s] = stat.get(s, 0) + 1
    print("annotation download:", stat, "of", len(todo))
    tv = {}
    for vid, fold, s in res:
        p = os.path.join(a.out, f"{vid}.json")
        if not os.path.exists(p):
            continue
        try:
            d = json.load(open(p))
        except Exception:
            continue
        boxes = [b for b in d.get("data", []) if norm_label(b.get("label", "")) == "tv_monitor"]
        if boxes:
            tv[vid] = {"fold": fold, "n_tv": len(boxes), "boxes": [{"uid": b.get("uid"), "label": b["label"], "segments": b["segments"]} for b in boxes]}
    json.dump(tv, open(a.tv_json, "w"))
    n_box = sum(v["n_tv"] for v in tv.values())
    dims = np.array([sorted(np.array(b["segments"]["obbAligned"]["axesLengths"], float)) for v in tv.values() for b in v["boxes"]])
    print(f"scenes with a tv_monitor box: {len(tv)}; boxes: {n_box}; fold counts:", {f: sum(1 for v in tv.values() if v['fold'] == f) for f in ('Training', 'Validation')})
    if len(dims):
        print("box dims sorted (thin, mid, large) m, median:", np.median(dims, 0).round(2).tolist(), "p10:", np.percentile(dims, 10, 0).round(2).tolist(), "p90:", np.percentile(dims, 90, 0).round(2).tolist())


# ----------------------------------------------------------------------------- build (windows)

import urllib.request, zipfile, io

FW, FH = 640, 480                      # vga_wide as stored (landscape sensor orientation; the iPad is held in any orientation)
SQ = 518                               # model resolution of the square variant


def rot_size(k):
    """Size (W, H) of a stored 640 x 480 frame after the upright rotation k (0: none, 1: 90 deg clockwise, 2: 180, 3: 90 deg counter-clockwise)."""
    return (FW, FH) if k in (0, 2) else (FH, FW)


def ns_hw(k):
    """Non-square variant (whole upright frame, long side 518, the other a multiple of 14): (H, W)."""
    return (392, 518) if k in (0, 2) else (518, 392)


def rot_pts(p, k):
    """Continuous pixel coordinates of points of the stored frame after cv2.rotate by k * 90 deg clockwise (k = 3: counter-clockwise)."""
    p = np.asarray(p, float)
    x, y = p[..., 0], p[..., 1]
    if k == 0:
        return p.copy()
    if k == 1:
        return np.stack([FH - y, x], -1)
    if k == 2:
        return np.stack([FW - x, FH - y], -1)
    return np.stack([y, FW - x], -1)


def rot_img(im, k):
    import cv2
    return {0: im, 1: cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE), 2: cv2.rotate(im, cv2.ROTATE_180), 3: cv2.rotate(im, cv2.ROTATE_90_COUNTERCLOCKWISE)}[k]


def up_rotation(R_w2c):
    """Rotation k that makes the frame upright. The ARKitScenes world is gravity aligned with z up; u = world up seen in the camera frame
    (x right, y down); the image is upright when u points to -y."""
    u = R_w2c[:, 2]
    if abs(u[1]) >= abs(u[0]):
        return 0 if u[1] < 0 else 2
    return 1 if u[0] < 0 else 3


def http_get(url, tries=4, timeout=120):
    for t in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=timeout).read()
        except Exception as e:
            err = e
            time.sleep(2 ** t)
    raise RuntimeError(f"download failed: {url}: {err}")


def parse_ts(name):
    m = re.search(r"_(\d+\.\d+)\.(png|pincam)$", name)
    return float(m.group(1)) if m else None


class Scene:
    """Poses (interpolated from the 10 Hz traj), per-frame intrinsics and the TV boxes of one scan."""

    def __init__(self, vid, fold, tv, root):
        from scipy.spatial.transform import Rotation, Slerp
        self.vid, self.fold, self.root = vid, fold, root
        d = os.path.join(root, "scenes", vid); os.makedirs(d, exist_ok=True)
        url = f"{BASE}/raw/{fold}/{vid}"
        tp = os.path.join(d, "lowres_wide.traj")
        if not os.path.exists(tp):
            open(tp, "wb").write(http_get(url + "/lowres_wide.traj"))
        ts, R, t = read_traj(tp)
        ts, o = np.unique(ts, return_index=True); R, t = R[o], t[o]
        self.C_traj = -np.einsum("nji,nj->ni", R, t)                      # camera centre = -R^T t
        self.slerp = Slerp(ts, Rotation.from_matrix(R)); self.t0, self.t1, self.ts = ts[0], ts[-1], ts
        ip = os.path.join(d, "vga_wide_intrinsics.zip")
        if not os.path.exists(ip):
            open(ip, "wb").write(http_get(url + "/vga_wide_intrinsics.zip", timeout=300))
        self.intr = {}
        with zipfile.ZipFile(ip) as z:
            for n in z.namelist():
                if n.endswith(".pincam"):
                    w, h, fx, fy, cx, cy = np.array(z.read(n).decode().split(), float)
                    self.intr[round(parse_ts(n), 3)] = (w, h, fx, fy, cx, cy)
        self.boxes = []
        for b in tv["boxes"]:
            _, sz, _, c = box_corners(b)
            self.boxes.append({"uid": b.get("uid"), "faces": screen_faces(b), "size": sz.tolist(), "centroid": c.tolist()})

    def pose(self, tq):
        """World-to-camera (R, t) and camera centre at time tq (slerp / linear between the 10 Hz poses)."""
        tq = min(max(tq, self.t0), self.t1)
        R = self.slerp([tq]).as_matrix()[0]
        C = np.array([np.interp(tq, self.ts, self.C_traj[:, i]) for i in range(3)])
        return R, -R @ C, C

    def K(self, tq):
        k = self.intr.get(round(tq, 3))
        if k is None:                                                    # nearest intrinsics timestamp
            ks = np.array(sorted(self.intr)); k = self.intr[float(ks[np.argmin(np.abs(ks - tq))])]
        w, h, fx, fy, cx, cy = k
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def face_in_frame(sc, box, tq, win=None, k=0):
    """The screen face of a box seen at time tq: (polygon in the pixels of the frame rotated by k, inside fraction within the rectangle win =
    (x0, y0, x1, y1) or the whole rotated frame, polygon area in px^2, viewing cosine, depth of the face centre, area inside win) or None when
    no face looks at the camera."""
    R, t, C = sc.pose(tq); K = sc.K(tq)
    best = None
    for corners, n in box["faces"]:
        cen = corners.mean(0)
        v = C - cen; dist = np.linalg.norm(v)
        cosv = float(n @ v / (dist + 1e-9))
        if cosv <= 0.2:                                                  # not facing the camera (or grazing)
            continue
        uv, z = project(corners, R, t, K)
        if (z < 0.1).any():
            continue
        uv = rot_pts(uv, k)
        area = poly_area(uv)
        if area < 1.0:
            continue
        Wr, Hr = rot_size(k)
        x0, y0, x1, y1 = win if win is not None else (0, 0, Wr, Hr)
        clipped = clip_poly_to_rect(uv, x0, y0, x1, y1)
        a_in = poly_area(clipped) if len(clipped) >= 3 else 0.0
        zc = float((cen @ R.T + t)[2])
        if best is None or a_in > best[5]:
            best = (uv, a_in / area, area, cosv, zc, a_in)
    return best


def find_windows(sc, vga_ts, levels, n_refs=8, min_area=0.03, min_inside=0.5, max_rot=25.0, tol=0.35, max_dt=8.0, min_gap=2.0, rng=None):
    """Windows [(ref index, level, [4 frame indices], info)] where one TV box stays in view at natural camera motion."""
    rng = rng or np.random.default_rng(0)
    n = len(vga_ts)
    poses = [sc.pose(tq) for tq in vga_ts]
    Cs = np.stack([p[2] for p in poses]); Rs = np.stack([p[0] for p in poses])
    out = []
    for bi, box in enumerate(sc.boxes):
        # cheap visibility pass over the whole clip: face polygon inside the frame, big enough, facing the camera
        vis = np.zeros(n, bool); zc = np.zeros(n)
        for i in range(0, n):
            r = face_in_frame(sc, box, vga_ts[i])
            if r is not None and r[1] >= min_inside and r[2] >= min_area * FW * FH * 0.5:
                vis[i] = True; zc[i] = r[4]
        idx = np.nonzero(vis)[0]
        if len(idx) < 4:
            continue
        # references: greedy, at least min_gap seconds apart, random start for variety
        refs = []
        for i in idx[rng.permutation(len(idx))]:
            if all(abs(vga_ts[i] - vga_ts[j]) >= min_gap for j in refs):
                refs.append(i)
            if len(refs) >= n_refs:
                break
        for i in sorted(refs):
            z = zc[i]
            for s in levels:
                chosen, used = [], {i}
                for k in (1, 2, 3):
                    tgt = s * z * k / 3
                    d = np.linalg.norm(Cs - Cs[i], axis=1)
                    cand = [(abs(d[j] / tgt - 1), j) for j in idx if j not in used and abs(vga_ts[j] - vga_ts[i]) <= max_dt]
                    best = None
                    for e, j in sorted(cand):
                        if e > tol:
                            break
                        Rrel = Rs[j] @ Rs[i].T
                        if np.degrees(np.arccos(np.clip((np.trace(Rrel) - 1) / 2, -1, 1))) > max_rot:
                            continue
                        best = j
                        break
                    if best is None:
                        break
                    chosen.append(best); used.add(best)
                if len(chosen) == 3:
                    fr = [i] + chosen
                    out.append({"box": bi, "ref": int(i), "level": s, "frames": [int(f) for f in fr], "z": float(z),
                                "s_ach": float(np.linalg.norm(Cs[fr[-1]] - Cs[i]) / z)})
    return out


def crop_window(uv0, k, side=FH):
    """Square crop (side 480) of the upright frame, slid along its long axis to centre the polygon centroid of the reference frame."""
    Wr, Hr = rot_size(k)
    if Wr > Hr:
        cx = float(np.clip(uv0[:, 0], 0, Wr).mean()); x0 = int(np.clip(round(cx - side / 2), 0, Wr - side))
        return x0, 0, x0 + side, Hr
    cy = float(np.clip(uv0[:, 1], 0, Hr).mean()); y0 = int(np.clip(round(cy - side / 2), 0, Hr - side))
    return 0, y0, Wr, y0 + side


def to_variant(poly, variant, win, k):
    if variant == "sq":
        return (poly - np.array([win[0], win[1]])) * (SQ / FH)
    Hn, Wn = ns_hw(k); Wr, Hr = rot_size(k)
    return poly * np.array([Wn / Wr, Hn / Hr])


def raster(poly, hw):
    import cv2
    m = np.zeros(hw, np.uint8)
    cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    return m.astype(bool)


def read_frame(rz, name, tries=3):
    import cv2
    for t in range(tries):
        try:
            return cv2.imdecode(np.frombuffer(rz.read(name), np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            time.sleep(2)
    return None


def cmd_build(a):
    import cv2
    from remotezip import RemoteZip
    tv = json.load(open(a.tv_json))
    chosen = json.load(open(a.scenes))
    k_sh, n_sh = (int(x) for x in a.shard.split("/"))
    levels = [float(x) for x in a.levels.split(",")]
    rng = np.random.default_rng(1000 + k_sh)
    made = []
    for vid in chosen[k_sh::n_sh]:
        t_scene = time.time()
        try:
            sc = Scene(vid, tv[vid]["fold"], tv[vid], a.root)
            rz = RemoteZip(f"{BASE}/raw/{tv[vid]['fold']}/{vid}/vga_wide.zip")
            names = {round(parse_ts(n), 3): n for n in rz.namelist() if n.endswith(".png")}
            vga_ts = np.array(sorted(names))
            vga_ts = vga_ts[(vga_ts >= sc.t0) & (vga_ts <= sc.t1)]
            wins = find_windows(sc, vga_ts, levels, n_refs=a.n_refs, rng=rng)
        except Exception as e:
            print(f"[{vid}] FAILED: {e}", flush=True)
            continue
        got = {}
        for w in wins:
            box = sc.boxes[w["box"]]
            kk = up_rotation(sc.pose(vga_ts[w["ref"]])[0])
            r0 = face_in_frame(sc, box, vga_ts[w["ref"]], k=kk)
            win = crop_window(r0[0], kk)
            x0, y0, x1, y1 = win
            ok, polys = True, []
            for f in w["frames"]:
                r = face_in_frame(sc, box, vga_ts[f], win=win, k=kk)
                if r is None or r[1] < 0.5 or r[5] < 0.03 * FH * FH:
                    ok = False; break
                polys.append(r[0])
            if not ok:
                continue
            for f in w["frames"]:
                if f not in got:
                    im = read_frame(rz, names[round(float(vga_ts[f]), 3)])
                    if im is None:
                        got[f] = None
                        continue
                    got[f] = im
                    fp = os.path.join(a.root, "frames", vid, f"{vga_ts[f]:.3f}.png")
                    os.makedirs(os.path.dirname(fp), exist_ok=True)
                    cv2.imwrite(fp, im)
            if any(got.get(f) is None for f in w["frames"]):
                continue
            name = f"{vid}_{vga_ts[w['ref']]:.3f}_b{w['box']}_s{w['level']:.4f}"
            meta = {"scene": vid, "fold": tv[vid]["fold"], "box": w["box"], "box_size": box["size"], "level": w["level"], "s_ach": w["s_ach"], "z_tv": w["z"],
                    "ts": [float(vga_ts[f]) for f in w["frames"]], "rot_k": kk, "crop": [x0, y0, x1, y1], "polys_upright": [p.tolist() for p in polys]}
            for variant in ("sq", "ns"):
                d = os.path.join(a.root, "windows", variant, name); os.makedirs(d, exist_ok=True)
                masks = []
                for k, f in enumerate(w["frames"]):
                    im = rot_img(got[f], kk)
                    if variant == "sq":
                        out = cv2.resize(im[y0:y1, x0:x1], (SQ, SQ), interpolation=cv2.INTER_AREA)
                        hw = (SQ, SQ)
                    else:
                        hw = ns_hw(kk)
                        out = cv2.resize(im, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(os.path.join(d, f"{k:02d}.png"), out)
                    masks.append(raster(to_variant(polys[k], variant, win, kk), hw))
                masks = np.stack(masks)
                np.savez_compressed(os.path.join(d, "gt.npz"), mask=masks[0], masks=masks)
                json.dump({**meta, "variant": variant, "mask_frac": [float(m.mean()) for m in masks], "family": "arkit_tv"}, open(os.path.join(d, "meta.json"), "w"))
            made.append(name)
        print(f"[{vid}] boxes {len(sc.boxes)} frames {len(vga_ts)} windows {len(wins)} kept {sum(1 for m in made if m.startswith(vid))} {time.time() - t_scene:.0f}s", flush=True)
    print(f"[build shard {a.shard}] windows made: {len(made)}", flush=True)


def cmd_lists(a):
    wd = os.path.join(a.root, "windows")
    out = {"sq": [], "ns": []}
    meta = []
    for variant in out:
        for name in sorted(os.listdir(os.path.join(wd, variant))):
            d = os.path.join(wd, variant, name)
            if os.path.exists(os.path.join(d, "meta.json")):
                out[variant].append(d)
                if variant == "sq":
                    meta.append(json.load(open(os.path.join(d, "meta.json"))))
    os.makedirs(os.path.join(a.root, "lists"), exist_ok=True)
    for variant, lst in out.items():
        open(os.path.join(a.root, "lists", f"ark_{variant}.txt"), "w").write("\n".join(lst) + "\n")
    json.dump(meta, open(os.path.join(a.root, "lists", "ark_windows.json"), "w"))
    lv = {}
    for m in meta:
        lv[m["level"]] = lv.get(m["level"], 0) + 1
    print("windows:", len(out["sq"]), "scenes:", len({m["scene"] for m in meta}), "per level:", dict(sorted(lv.items())))


def cmd_choose(a):
    tv = json.load(open(a.tv_json))
    cand = []
    for vid, v in tv.items():
        dims = [sorted(np.array(b["segments"]["obbAligned"]["axesLengths"], float).tolist()) for b in v["boxes"]]
        ok = [d for d in dims if d[0] <= a.max_thin and d[2] >= a.min_large]
        if ok:
            cand.append((vid, max(d[2] for d in ok)))
    rng = np.random.default_rng(a.seed)
    cand.sort()
    rng.shuffle(cand)
    sel = [c[0] for c in cand[:a.n]]
    json.dump(sel, open(a.out, "w"))
    print(f"{len(cand)} candidate scenes (thin <= {a.max_thin} m, large >= {a.min_large} m); chose {len(sel)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ann"); p.add_argument("--splits", required=True); p.add_argument("--out", required=True); p.add_argument("--tv_json", required=True)
    p.add_argument("--threads", type=int, default=16)
    c = sub.add_parser("choose"); c.add_argument("--tv_json", required=True); c.add_argument("--out", required=True)
    c.add_argument("--n", type=int, default=60); c.add_argument("--seed", type=int, default=0)
    c.add_argument("--max_thin", type=float, default=0.30); c.add_argument("--min_large", type=float, default=0.5)
    b = sub.add_parser("build"); b.add_argument("--tv_json", required=True); b.add_argument("--scenes", required=True); b.add_argument("--root", required=True)
    b.add_argument("--shard", default="0/1"); b.add_argument("--levels", default="0.01,0.02,0.04,0.08,0.16,0.32"); b.add_argument("--n_refs", type=int, default=8)
    l = sub.add_parser("lists"); l.add_argument("--root", required=True)
    a = ap.parse_args()
    {"ann": cmd_ann, "choose": cmd_choose, "build": cmd_build, "lists": cmd_lists}[a.cmd](a)
