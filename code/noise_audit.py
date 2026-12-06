"""Correlated-noise audit (advisor 07:53, item 3): multi-frame, non-physical cue of warped prints.

Every trajectory / OOD print frame is a warp of ONE source frame, so that frame's sensor / render noise,
blur and JPEG pattern recurs in every print frame; scene frames have independent noise. A real filmed
poster would also get fresh sensor noise per frame, so this cue is non-physical.
Per sequence (each class of each pair) and frame k = 1..N-1: fit a RANSAC homography H from SIFT matches
of frames 0 and k; keep frame-0 pixels whose TRUE correspondence (from that class's GT depth of frame 0
and the GT cameras) lies within 0.5 px of H(x) (the dominant plane in scenes, everything in prints);
correlate the high-pass residuals (gray image minus Gaussian blur, sigma 1.5) of frame 0 at x and of
frame k at H(x). Sequence score = mean correlation over k. AUROC (print = positive) of that score per
twin set and per s, with a bootstrap 95% CI over scenes / sequences.
--aug applies the training transform of photo_aug (incl. noise / JPEG if enabled) to every frame first.
"""
import argparse, glob, json, os
from multiprocessing import Pool
import numpy as np
import cv2
from ood_scenes import ood_scene

AUG = False
MASK_FROM_SCENE = False   # twin roots: select pixels by the pair's SCENE valid-depth mask for both members (CO3D: depth only on the object)


def hp(g):
    return g - cv2.GaussianBlur(g, (0, 0), 1.0)


TOL_PX = 1.0          # alignment tolerance of H against the GT correspondence (0.5 px kept too few pixels)
FLAT_Q = 40           # keep the flattest 40% of aligned pixels (gradient of the sigma-2 blur): noise-dominated residuals


def seq_score(sd, mask_sd=None):
    fr = [cv2.imread(f) for f in sorted(glob.glob(os.path.join(sd, "[0-9][0-9].png")))]
    if AUG:
        from photo_aug import jitter_seq_bgr_uint8
        import zlib
        fr = jitter_seq_bgr_uint8(fr, np.random.default_rng(zlib.crc32(sd.encode())))
    meta = json.load(open(os.path.join(sd, "meta.json")))
    K = np.asarray(meta["K"]); cams = meta["cams"]
    d0 = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float32)
    h, w = d0.shape
    g = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in fr]
    r0 = hp(g[0])
    sift = cv2.SIFT_create(4000)
    k0, des0 = sift.detectAndCompute(fr[0], None)
    vv, uu = np.mgrid[0:h, 0:w]
    y0, x0 = int(0.1 * h), int(0.1 * w)
    sel = np.zeros((h, w), bool); sel[y0:h - y0, x0:w - x0] = True
    sel &= d0 > 0
    if mask_sd is not None:                                            # same pixel population for scene and print twins
        sel &= np.load(os.path.join(mask_sd, "gt_depth.npz"))["depth"][0].astype(np.float32) > 0
    rays = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1], np.ones((h, w))], -1)
    X0 = rays[sel] * d0[sel][:, None]
    R0, t0 = np.asarray(cams[0]["R_cw"]), np.asarray(cams[0]["t_cw"])
    cors = []
    for k in range(1, len(fr)):
        kk, desk = sift.detectAndCompute(fr[k], None)
        if des0 is None or desk is None or len(k0) < 20 or len(kk) < 20:
            continue
        m = [x[0] for x in cv2.BFMatcher().knnMatch(des0, desk, k=2) if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(m) < 20:
            continue
        pa = np.float32([k0[q.queryIdx].pt for q in m]); pb = np.float32([kk[q.trainIdx].pt for q in m])
        H, _ = cv2.findHomography(pa, pb, cv2.RANSAC, 1.0)
        if H is None:
            continue
        Rk, tk = np.asarray(cams[k]["R_cw"]), np.asarray(cams[k]["t_cw"])
        R = Rk @ R0.T; t = tk - R @ t0
        Xk = X0 @ R.T + t
        ok = Xk[:, 2] > 0
        xt = np.stack([K[0, 0] * Xk[:, 0] / Xk[:, 2] + K[0, 2] - 0.5, K[1, 1] * Xk[:, 1] / Xk[:, 2] + K[1, 2] - 0.5], -1)
        src = np.stack([uu[sel], vv[sel]], -1).astype(np.float32)          # pixel indices (cv2 point convention)
        xh = cv2.perspectiveTransform(src[None], H)[0]
        good = ok & (np.linalg.norm(xh - xt, axis=1) < TOL_PX) & (xh[:, 0] >= 0) & (xh[:, 0] < w - 1) & (xh[:, 1] >= 0) & (xh[:, 1] < h - 1)
        if good.sum() < 300:
            continue
        gb = cv2.GaussianBlur(g[0], (0, 0), 2.0)
        gm = np.hypot(cv2.Sobel(gb, cv2.CV_32F, 1, 0), cv2.Sobel(gb, cv2.CV_32F, 0, 1))[sel]
        good &= gm <= np.percentile(gm[good], FLAT_Q)
        if good.sum() < 150:
            continue
        rk = hp(g[k])
        a = r0[sel][good]
        from score import sample_bilinear                              # (cv2.remap fails for > 32767 sample rows)
        b = sample_bilinear(rk, xh[good] + 0.5)                        # sample_bilinear takes pixel-centre coordinates
        a = a - a.mean(); b = b - b.mean()
        cors.append(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12)))
    return float(np.mean(cors)) if cors else None


def rows_of(root):
    out = []
    if os.path.isfile(root):
        for sd in [l.strip() for l in open(root) if l.strip()]:
            m = json.load(open(os.path.join(sd, "meta.json")))
            b = os.path.basename(sd)
            g = "_".join(b.split("_")[:3]) if b.startswith("ai_") else ood_scene(b.rsplit("_", 1)[0])   # OOD: scene-level clusters
            out.append((sd, 1 if m["cls"] == "print" else 0, m["s"], g, sd.replace("/print/", "/scene/")))   # mask source: the scene twin
    else:
        for f in sorted(glob.glob(os.path.join(root, "index_*.jsonl"))):
            for l in open(f):
                r = json.loads(l)
                out += [(r["scene_dir"], 0, r["s"], r["src_scene"], r["scene_dir"]), (r["print_dir"], 1, r["s"], r["src_scene"], r["scene_dir"])]
    return [x for x in out if x[2] > 0]


def score_row(x):
    try:
        return x, seq_score(x[0], x[4] if (MASK_FROM_SCENE and len(x) > 4) else None)
    except Exception:
        return x, None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True, help="name=twin root (index_*.jsonl) or F1-style list file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise_jpeg", action="store_true", help="with --aug: also the noise / JPEG re-encode fix")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--mask_from_scene", action="store_true", help="both members scored on the scene twin's valid-depth pixels (twin roots and F1-style lists)")
    ap.add_argument("--max_seq", type=int, default=1600, help="random subset per set (speed)")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    AUG = a.aug
    MASK_FROM_SCENE = a.mask_from_scene
    if a.noise_jpeg:
        import photo_aug
        photo_aug.NOISE_JPEG = True
    from sklearn.metrics import roc_auc_score
    rep = {}
    for kv in a.roots:
        name, root = kv.split("=")
        rows = rows_of(root)
        if len(rows) > a.max_seq:
            rows = [rows[i] for i in sorted(np.random.default_rng(0).choice(len(rows), a.max_seq, replace=False))]
        with Pool(a.workers) as p:
            res = [(x, s) for x, s in p.map(score_row, rows, chunksize=4) if s is not None]
        y = np.array([x[1] for x, s in res]); sc = np.array([s for x, s in res]); g = np.array([x[3] for x, s in res]); sv = np.array([x[2] for x, s in res])
        if len(set(y)) < 2:
            rep[name] = {"n_seq": int(len(res)), "auroc": None, "note": "fewer than two classes scored"}
            print(name, rep[name], flush=True); continue
        rng = np.random.default_rng(0); ug = np.array(sorted(set(g))); idx = {u: np.nonzero(g == u)[0] for u in ug}; bs = []
        for _ in range(500):
            ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
            if len(set(y[ii])) == 2:
                bs.append(roc_auc_score(y[ii], sc[ii]))
        out = {"n_seq": int(len(res)), "n_groups": int(len(ug)), "auroc": float(roc_auc_score(y, sc)), "auroc_ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None,
               "n_scored_scene": int((y == 0).sum()), "n_scored_print": int((y == 1).sum()),
               "median_corr_scene": float(np.median(sc[y == 0])), "median_corr_print": float(np.median(sc[y == 1])), "per_s": {}}
        for s_ in sorted(set(sv)):
            ii = np.nonzero(sv == s_)[0]
            if len(set(y[ii])) == 2:
                out["per_s"][str(s_)] = {"n": int(len(ii)), "auroc": float(roc_auc_score(y[ii], sc[ii]))}
        rep[name] = out
        print(name, json.dumps({k: v for k, v in out.items() if k != "per_s"}), flush=True)
    json.dump(rep, open(a.out, "w"), indent=1)
