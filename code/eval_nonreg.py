"""Non-regression benchmarks (gate G2.c): CO3Dv2 camera pose and ETH3D point maps / depth, base vs fine-tuned.

CO3D (VGGT protocol; vggt repo branch `evaluation`, evaluation/test_co3d.py): the fixed fast_eval subset of
fetch_co3d_subset.py (41 categories, <= 10 test sequences each, 10 random frames per sequence, seed 0).
Images: vggt load_and_preprocess_images (crop mode, width 518); bf16 autocast; fp32 matmul 'highest', no TF32.
Prediction: world-to-camera extrinsics from the last pose encoding. For all 45 frame pairs: relative rotation
angle (quaternion form) and relative translation direction angle (sign-ambiguous, min(e, 180-e)).
AUC@T = mean over the 1-degree bins of [0, T) of the cumulative fraction of pairs with max(rot, trans) error
below the bin edge; computed per category on its pooled pairs, then averaged over categories (as the
official script). 95% CI: bootstrap over sequences, stratified by category.

ETH3D (13 high-res training scenes, prep_eth3d.py; pi3 protocol, yyfz/Pi3 branch `evaluation`, mv_recon):
GT points = GT depth (518x350, valid = depth > 1e-4) unprojected with GT cameras. Two frame settings:
  pi3_kf5      every 5th image of the scene (the pi3 seq-id map); predicted points aligned to GT by Umeyama
               Sim(3) on corresponding valid pixels, then point-to-point ICP (threshold 0.1 m; numpy port of
               the open3d call pi3 uses, open3d does not load on Quartz);
               Accuracy / Completeness (nearest-neighbour distance, mean and median), normal consistency.
  vggt_rand10  10 random images per scene (VGGT paper Sec. 4.3; `--eth3d_draws` draws per scene), Umeyama
               only (no ICP); Accuracy, Completeness, Overall = (Acc + Comp) / 2.
Point sources: 'point' = point head (VGGT world_points; pi3 points), 'depthcam' = predicted depth unprojected
with predicted cameras (VGGT). No confidence filtering. Depth (depth head, VGGT; pi3 local z): one median
scale per sequence (frame set), then per view AbsRel, delta<1.25, delta<1.03; view mean -> scene value.
95% CI: bootstrap over scenes (draws are averaged within a scene first).

val-CO3D (--bench co3d_val): the same CO3D protocol on 41 held-out TRAIN-split sequences (one per category,
make_co3d_val.py), for checkpoint selection; never used for reported numbers.

Usage:  eval_nonreg.py --model vggt [--ckpt sd.pt] --bench co3d,eth3d --out out_{bench}.json
        eval_nonreg.py --compare base_{bench}.json ft_{bench}.json   (paired bootstrap of the relative change)
"""
import argparse, glob, hashlib, json, os, sys, time
import numpy as np

ROOT = os.environ.get("R3D_ROOT", "<project_root>")
VGGT_REPO = os.environ.get("VGGT_REPO", os.path.join(ROOT, "code/third_party/vggt"))
PI3_REPO = os.path.join(ROOT, "code/third_party/Pi3")
CO3D_SUBSET = os.path.join(ROOT, "data/co3d_subset/subset.json")
CO3D_VAL_SUBSET = os.path.join(ROOT, "data/co3d_val/subset.json")       # val-CO3D (make_co3d_val.py)
ETH3D_ROOT = os.path.join(ROOT, "data/eth3d")
ETH3D_SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes",
                "playground", "relief", "relief_2", "terrace", "terrains"]
PI3_KF5_N = {"courtyard": 8, "delivery_area": 9, "electro": 9, "facade": 16, "kicker": 7, "meadow": 3, "office": 6,
             "pipes": 3, "playground": 8, "relief": 7, "relief_2": 7, "terrace": 5, "terrains": 9}  # pi3 seq-id map sizes
AUC_T = (30, 15, 5, 3)
if VGGT_REPO not in sys.path:
    sys.path.insert(0, VGGT_REPO)


# ----------------------------------------------------------------------------- pose metrics (test_co3d.py)

def rel_pose_errors(pred_w2c, gt_w2c):
    """[N,3|4,4] world-to-camera (OpenCV) -> rotation and translation-direction angle errors (deg) of all
    N(N-1)/2 pairs, as se3_to_relative_pose_error() of test_co3d.py (computed in float64)."""
    import torch
    from vggt.utils.rotation import mat_to_quat
    from vggt.utils.geometry import closed_form_inverse_se3

    def se3(a):
        a = torch.as_tensor(np.asarray(a, np.float64))
        if a.shape[-2] == 3:
            a = torch.cat([a, torch.tensor([0, 0, 0, 1.0], dtype=a.dtype).expand(a.shape[0], 1, 4)], 1)
        return a
    p, g = se3(pred_w2c), se3(gt_w2c)
    i1, i2 = torch.combinations(torch.arange(p.shape[0]), 2, with_replacement=False).unbind(-1)
    rg = g[i1].bmm(closed_form_inverse_se3(g[i2]))
    rp = p[i1].bmm(closed_form_inverse_se3(p[i2]))
    qp, qg = mat_to_quat(rp[:, :3, :3]), mat_to_quat(rg[:, :3, :3])
    loss_q = (1 - (qp * qg).sum(dim=1) ** 2).clamp(min=1e-15)
    r_err = torch.arccos(1 - 2 * loss_q) * 180 / np.pi
    t, tg = rp[:, :3, 3], rg[:, :3, 3]
    t = t / (torch.norm(t, dim=1, keepdim=True) + 1e-15)
    tg = tg / (torch.norm(tg, dim=1, keepdim=True) + 1e-15)
    loss_t = torch.clamp_min(1.0 - torch.sum(t * tg, dim=1) ** 2, 1e-15)
    t_err = torch.acos(torch.sqrt(1 - loss_t))
    t_err[torch.isnan(t_err) | torch.isinf(t_err)] = 1e6
    t_err = t_err * 180.0 / np.pi
    t_err = torch.min(t_err, (180 - t_err).abs())
    return r_err.numpy(), t_err.numpy()


def auc_np(r_err, t_err, max_threshold=30):
    """calculate_auc_np() of test_co3d.py."""
    max_err = np.max(np.stack([r_err, t_err], 1), axis=1)
    hist, _ = np.histogram(max_err, bins=np.arange(max_threshold + 1))
    return float(np.mean(np.cumsum(hist.astype(float) / float(len(max_err)))))


def pair_counts(r_err, t_err):
    """Per-sequence sufficient statistics for every AUC threshold and RRA/RTA@30."""
    m = np.maximum(r_err, t_err)
    c = {f"h{T}": np.histogram(m, bins=np.arange(T + 1))[0] for T in AUC_T}
    c.update(n=len(m), rra30=int(np.sum(r_err < 30)), rta30=int(np.sum(t_err < 30)),
             rra5=int(np.sum(r_err < 5)), rta5=int(np.sum(t_err < 5)))
    return c


def co3d_metrics(rows, idx_by_cat=None, cat_idx=None):
    """Official aggregation (category AUC on pooled pairs, mean over categories). idx_by_cat: optional
    {cat: [B, m] row indices} for a (stratified) bootstrap -> arrays of length B. cat_idx: optional
    [B, n_cat] category indices (bootstrap over categories, used when each category has one sequence)."""
    cats = sorted({r["category"] for r in rows})
    out = {}
    per_cat = {k: [] for k in [f"auc{T}" for T in AUC_T] + ["rra30", "rta30", "rra5", "rta5"]}
    for c in cats:
        rr = [r for r in rows if r["category"] == c]
        H = {T: np.stack([np.asarray(r[f"h{T}"]) for r in rr]) for T in AUC_T}
        n = np.array([r["n"] for r in rr], float)
        s = {k: np.array([r[k] for r in rr], float) for k in ["rra30", "rta30", "rra5", "rta5"]}
        if idx_by_cat is None:
            sel = np.arange(len(rr))[None]
        else:
            sel = idx_by_cat[c]
        nn = n[sel].sum(1)
        for T in AUC_T:
            h = H[T][sel].sum(1)                                                   # [B, T]
            per_cat[f"auc{T}"].append(np.mean(np.cumsum(h / nn[:, None], 1), 1))
        for k in s:
            per_cat[k].append(s[k][sel].sum(1) / nn)
    for k, v in per_cat.items():
        v = np.stack(v)                                                            # [n_cat, B]
        out[k] = (v[cat_idx, 0].mean(1) if cat_idx is not None else v.mean(0)) * 100   # percent, as reported
    if cat_idx is not None:
        return out
    allp = np.concatenate([np.maximum(np.asarray(r["r_err"]), np.asarray(r["t_err"])) for r in rows])
    if idx_by_cat is None:
        out["auc30_pooled"] = np.array([auc_np(allp, allp, 30) * 100])
    return out


def co3d_boot(rows, B, seed):
    """Bootstrap replicates of every CO3D metric: sequences resampled within category; if no category
    has more than one sequence (val-CO3D), categories are resampled instead. Same seed -> same indices
    for two runs on the same rows (paired)."""
    cats = sorted({r["category"] for r in rows})
    if max(sum(r["category"] == c for r in rows) for c in cats) <= 1:
        idx = np.random.default_rng(seed).integers(0, len(cats), size=(B, len(cats)))
        return co3d_metrics(rows, cat_idx=idx), f"{B}x, categories resampled (1 sequence per category)"
    return co3d_metrics(rows, co3d_boot_idx(rows, B, seed)), f"{B}x, sequences resampled within category"


def co3d_boot_idx(rows, B, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for c in sorted({r["category"] for r in rows}):
        m = sum(r["category"] == c for r in rows)
        out[c] = rng.integers(0, m, size=(B, m))
    return out


# ----------------------------------------------------------------------------- point-map / depth metrics

def umeyama(X, Y):
    """Sim(3) c, R, t with c R X + t ~ Y; X, Y: [3, n] (pi3 mv_recon/utils.py, from CUT3R)."""
    mu_x, mu_y = X.mean(1, keepdims=True), Y.mean(1, keepdims=True)
    var_x = np.square(X - mu_x).sum(0).mean()
    cov = ((Y - mu_y) @ (X - mu_x).T) / X.shape[1]
    U, D, VH = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(VH) < 0:
        S[-1, -1] = -1
    c = np.trace(np.diag(D) @ S) / var_x
    R = U @ S @ VH
    return c, R, mu_y - c * R @ mu_x


def kdtree(pts):
    from scipy.spatial import cKDTree
    return cKDTree(pts)


def nn_dist(src, dst, src_n=None, dst_n=None, tree=None):
    """For each point of `src` the distance to its nearest neighbour in `dst` (+ |normal dot|, as pi3)."""
    d, i = (tree or kdtree(dst)).query(src, workers=-1)
    nc = None if src_n is None else np.abs(np.sum(src_n * dst_n[i], -1))
    return d, nc


def icp_point_to_point(P, G, thr=0.1, max_iter=30, rel_fitness=1e-6, rel_rmse=1e-6, tree=None):
    """numpy/scipy port of open3d registration_icp(source=P, target=G, thr, identity,
    TransformationEstimationPointToPoint(with_scaling=False), ICPConvergenceCriteria() defaults):
    nearest neighbour within `thr`, rigid Umeyama/Kabsch update, stop when fitness and inlier RMSE both
    change by < 1e-6. (open3d 0.20 in envs/3d does not load on Quartz: GLIBC_2.32 missing.)"""
    tree = tree or kdtree(G)

    def corr(X):
        d, i = tree.query(X, distance_upper_bound=thr, workers=-1)
        m = np.isfinite(d)
        return m, i, (m.mean() if len(m) else 0.0), (np.sqrt(np.mean(d[m] ** 2)) if m.any() else 0.0)
    T, X = np.eye(4), P.copy()
    m, i, fit, rmse = corr(X)
    for _ in range(max_iter):
        if m.sum() < 3:
            break
        A, B = X[m], G[i[m]]
        mu_a, mu_b = A.mean(0), B.mean(0)
        U, _, VH = np.linalg.svd((B - mu_b).T @ (A - mu_a) / len(A))
        S = np.eye(3)
        if np.linalg.det(U) * np.linalg.det(VH) < 0:
            S[-1, -1] = -1
        R = U @ S @ VH
        t = mu_b - R @ mu_a
        X = X @ R.T + t
        upd = np.eye(4); upd[:3, :3] = R; upd[:3, 3] = t
        T = upd @ T
        fit0, rmse0 = fit, rmse
        m, i, fit, rmse = corr(X)
        if abs(fit0 - fit) < rel_fitness and abs(rmse0 - rmse) < rel_rmse:
            break
    return X, T, float(fit), float(rmse)


def estimate_normals(X, knn=30, tree=None, chunk=200000):
    """open3d PointCloud.estimate_normals() default (KNN 30, smallest-eigenvalue eigenvector of the
    neighbourhood covariance); orientation is arbitrary, the metric uses |n1 . n2|."""
    tree = tree or kdtree(X)
    N = np.empty_like(X)
    k = min(knn, len(X))
    for s in range(0, len(X), chunk):
        _, idx = tree.query(X[s:s + chunk], k=k, workers=-1)
        nb = X[idx]                                                              # [n,k,3]
        nb = nb - nb.mean(1, keepdims=True)
        cov = np.einsum("nki,nkj->nij", nb, nb) / k
        _, V = np.linalg.eigh(cov)
        N[s:s + chunk] = V[:, :, 0]
    return N


def pointmap_metrics(pred, gt, valid, icp=False, icp_thr=0.1):
    """pred, gt: [S,H,W,3]; valid: [S,H,W]. Umeyama on valid correspondences (+ optional ICP and normals,
    pi3 mv_recon/eval.py steps 5-10)."""
    P = pred[valid].astype(np.float64)
    G = gt[valid].astype(np.float64)
    c, R, t = umeyama(P.T, G.T)
    P = c * P @ R.T + t.T
    out = {"umeyama_scale": float(c), "n_points": int(len(P))}
    tg, tp = kdtree(G), kdtree(P)
    acc, _ = nn_dist(P, G, tree=tg)
    comp, _ = nn_dist(G, P, tree=tp)
    out.update(acc=float(acc.mean()), comp=float(comp.mean()), acc_med=float(np.median(acc)),
               comp_med=float(np.median(comp)))
    out["overall"] = 0.5 * (out["acc"] + out["comp"])
    if icp:
        P2, T, fit, rmse = icp_point_to_point(P, G, icp_thr, tree=tg)
        tp2 = kdtree(P2)
        Pn, Gn = estimate_normals(P2, tree=tp2), estimate_normals(G, tree=tg)
        acc, nc1 = nn_dist(P2, G, Pn, Gn, tree=tg)
        comp, nc2 = nn_dist(G, P2, Gn, Pn, tree=tp2)
        out.update(icp_acc=float(acc.mean()), icp_acc_med=float(np.median(acc)), icp_comp=float(comp.mean()),
                   icp_comp_med=float(np.median(comp)), icp_nc=float(0.5 * (nc1.mean() + nc2.mean())),
                   icp_nc_med=float(0.5 * (np.median(nc1) + np.median(nc2))), icp_fitness=fit, icp_rmse=rmse,
                   icp_rot_deg=float(np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1)))),
                   icp_trans=float(np.linalg.norm(T[:3, 3])))
        out["icp_overall"] = 0.5 * (out["icp_acc"] + out["icp_comp"])
    return out


def depth_metrics(pred, gt, valid):
    """pred, gt: [S,H,W]; one median scale for the whole frame set, then per-view AbsRel / delta."""
    s = np.median(gt[valid]) / np.median(pred[valid])
    absrel, d125, d103 = [], [], []
    for p, g, m in zip(pred, gt, valid):
        if m.sum() == 0:
            continue
        p, g = s * p[m].astype(np.float64), g[m].astype(np.float64)
        r = np.maximum(p / g, g / p)
        absrel.append(np.mean(np.abs(p - g) / g)); d125.append(np.mean(r < 1.25)); d103.append(np.mean(r < 1.03))
    return {"depth_scale": float(s), "absrel": float(np.mean(absrel)), "d125": float(np.mean(d125)),
            "d103": float(np.mean(d103)), "n_views": len(absrel)}


def eth3d_scene_values(rows, key, setting):
    """Mean of `key` per scene (over draws) in scene order -> (scenes, values)."""
    sc = [s for s in ETH3D_SCENES if any(r["scene"] == s and r["setting"] == setting and key in r for r in rows)]
    return sc, np.array([np.mean([r[key] for r in rows if r["scene"] == s and r["setting"] == setting and key in r])
                         for s in sc])


def bootstrap_ci(vals, B=2000, seed=0):
    vals = np.asarray(vals, float)
    idx = np.random.default_rng(seed).integers(0, len(vals), size=(B, len(vals)))
    bm = vals[idx].mean(1)
    return float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


# ----------------------------------------------------------------------------- models

class VGGTRunner:
    name = "vggt"

    def __init__(self, ckpt=None, device="cuda"):
        import torch
        from vggt.models.vggt import VGGT
        from safetensors.torch import load_file
        torch.set_float32_matmul_precision("highest")      # as test_co3d.py
        torch.backends.cudnn.allow_tf32 = False
        snap = glob.glob(os.path.join(ROOT, "hf_cache/hub/models--facebook--VGGT-1B/snapshots/*/model.safetensors"))
        assert snap, "VGGT-1B snapshot not found"
        self.weights = ckpt or snap[0]
        sd = load_file(snap[0]) if ckpt is None else torch.load(ckpt, map_location="cpu", weights_only=True)
        self.model = VGGT()
        self.model.load_state_dict(sd, strict=True)
        self.model = self.model.to(device).eval()
        self.device = device
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    def load(self, paths, bench):
        from vggt.utils.load_fn import load_and_preprocess_images
        return load_and_preprocess_images(paths)            # crop mode, width 518

    def infer(self, images):
        import torch
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        from vggt.utils.geometry import unproject_depth_map_to_point_map
        images = images.to(self.device)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                pred = self.model(images)
        torch.cuda.synchronize(); dt = time.time() - t0
        ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
        ext, intr = ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy()
        depth = pred["depth"][0].float().cpu().numpy()                       # [S,H,W,1]
        return {"extrinsic": ext, "depth": depth[..., 0], "fwd_s": dt,
                "point": pred["world_points"][0].float().cpu().numpy(),
                "depthcam": unproject_depth_map_to_point_map(depth, ext, intr).astype(np.float32)}


class Pi3Runner:
    """pi3 (yyfz233/Pi3), with pi3's own evaluation preprocessing (utils/interfaces.py load_and_resize14:
    PIL LANCZOS to a fixed width, height rounded to a multiple of 14; width 512 for relpose, 518 for mv_recon)."""
    name = "pi3"
    WIDTH = {"co3d": 512, "eth3d": 518}

    def __init__(self, ckpt=None, device="cuda"):
        import torch
        if PI3_REPO not in sys.path:
            sys.path.insert(0, PI3_REPO)
        from pi3.models.pi3 import Pi3
        if ckpt is None:
            self.model = Pi3.from_pretrained("yyfz233/Pi3")
            self.weights = "yyfz233/Pi3"
        else:
            self.model = Pi3()
            self.model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
            self.weights = ckpt
        self.model = self.model.to(device).eval()
        self.device = device
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    def load(self, paths, bench):
        import torch
        import torch.nn.functional as F
        import torchvision.transforms as tvf
        from PIL import Image
        ims = [Image.open(p).convert("RGB") for p in paths]
        w0, h0 = ims[0].size
        W = self.WIDTH[bench]
        H = round(h0 * (W / w0) / 14) * 14
        x = torch.stack([tvf.ToTensor()(im.resize((W, H), Image.Resampling.LANCZOS)) for im in ims])
        return F.interpolate(x, ((H // 14) * 14, (W // 14) * 14), mode="bilinear", align_corners=False, antialias=True)

    def infer(self, images):
        import torch
        images = images.to(self.device)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=self.dtype):
                pred = self.model(images[None])
        torch.cuda.synchronize(); dt = time.time() - t0
        c2w = pred["camera_poses"][0].double().cpu().numpy()
        return {"extrinsic": np.linalg.inv(c2w)[:, :3], "depth": pred["local_points"][0, ..., 2].float().cpu().numpy(),
                "point": pred["points"][0].float().cpu().numpy(), "fwd_s": dt}


def resize_to(a, hw):
    """[S,h,w(,C)] -> [S,H,W(,C)] with bilinear + antialias (pi3 aligns predictions to the GT grid this way)."""
    if a.shape[1:3] == tuple(hw):
        return a
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(a if a.ndim == 4 else a[..., None]).permute(0, 3, 1, 2)
    t = F.interpolate(t, hw, mode="bilinear", align_corners=False, antialias=True).permute(0, 2, 3, 1).numpy()
    return t if a.ndim == 4 else t[..., 0]


# ----------------------------------------------------------------------------- benchmarks

def run_co3d(runner, subset_path, limit=None):
    sub = json.load(open(subset_path))
    rows = sub["rows"][:limit] if limit else sub["rows"]
    out = []
    t0 = time.time()
    for i, r in enumerate(rows):
        paths = [os.path.join(sub["image_root"], fp) for fp in r["filepaths"]]
        pred = runner.infer(runner.load(paths, "co3d"))
        re, te = rel_pose_errors(pred["extrinsic"], np.asarray(r["extri_opencv"]))
        row = {"category": r["category"], "seq": r["seq"], "ids": r["ids"], "r_err": re.tolist(), "t_err": te.tolist(),
               "auc30_seq": auc_np(re, te, 30) * 100, "fwd_s": pred["fwd_s"]}
        row.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pair_counts(re, te).items()})
        out.append(row)
        if i % 50 == 0:
            print(f"  [co3d] {i}/{len(rows)} {r['category']}/{r['seq']} auc30_seq={row['auc30_seq']:.1f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return out, {"subset": subset_path, "subset_sha256": sha256(subset_path), "n_rows_subset": len(sub["rows"]),
                 "n_skipped_subset": len(sub["skipped"]), "wall_s": time.time() - t0}


def summarize_co3d(rows, B=2000, seed=0):
    from collections import Counter
    point = co3d_metrics(rows)
    boot, how = co3d_boot(rows, B, seed)
    s = {"n_sequences": len(rows), "n_categories": len({r["category"] for r in rows}), "n_pairs": int(sum(r["n"] for r in rows)),
         "seqs_per_category": dict(Counter(r["category"] for r in rows)), "bootstrap": how}
    for k, v in point.items():
        s[k] = {"mean": float(v[0])}
        if k in boot:
            s[k].update(ci95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))])
    s["fwd_s_per_seq"] = float(np.nanmean([r.get("fwd_s", np.nan) for r in rows]))
    return s


def eth3d_frames(n, setting, draw, scene_idx, seed):
    if setting == "pi3_kf5":
        return list(range(0, n, 5))
    rng = np.random.default_rng([seed, draw, scene_idx])
    return [int(i) for i in rng.choice(n, min(10, n), replace=False)]   # random order: frame 0 = reference


def run_eth3d(runner, root, draws=3, seed=0, scenes=None, settings=("pi3_kf5", "vggt_rand10")):
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    out, t0 = [], time.time()
    for si, sc in enumerate(scenes or ETH3D_SCENES):
        gt = np.load(os.path.join(root, sc, "gt_eval518.npz"))
        names = [str(x) for x in gt["names"]]
        for setting in settings:
            for d in range(1 if setting == "pi3_kf5" else draws):
                ids = eth3d_frames(len(names), setting, d, si, seed)
                if setting == "pi3_kf5":
                    assert len(ids) == PI3_KF5_N[sc], (sc, len(ids))
                paths = [os.path.join(root, sc, "images", "custom_undistorted", names[i]) for i in ids]
                pred = runner.infer(runner.load(paths, "eth3d"))
                gd = gt["depth"][ids]
                valid = gd > 1e-4
                gpts = unproject_depth_map_to_point_map(gd[..., None], gt["extrinsics_w2c"][ids][:, :3], gt["K"][ids])
                row = {"scene": sc, "setting": setting, "draw": d, "ids": ids, "fwd_s": pred["fwd_s"],
                       "n_valid": int(valid.sum())}
                for src in ("point", "depthcam"):
                    if src in pred:
                        m = pointmap_metrics(resize_to(pred[src], gd.shape[1:]), gpts, valid, icp=(setting == "pi3_kf5"))
                        row.update({f"{src}_{k}": v for k, v in m.items()})
                row.update({f"depth_{k}": v for k, v in depth_metrics(resize_to(pred["depth"], gd.shape[1:]), gd, valid).items()})
                out.append(row)
                print(f"  [eth3d] {sc} {setting} d{d} n={len(ids)} point_overall={row.get('point_overall', float('nan')):.3f} "
                      f"point_icp_acc={row.get('point_icp_acc', float('nan')):.3f} absrel={row['depth_absrel']:.3f} "
                      f"{time.time()-t0:.0f}s", flush=True)
    return out, {"root": root, "draws": draws, "seed": seed, "wall_s": time.time() - t0}


ETH3D_KEYS = {"pi3_kf5": ["{s}_icp_acc", "{s}_icp_acc_med", "{s}_icp_comp", "{s}_icp_comp_med", "{s}_icp_overall",
                          "{s}_icp_nc", "{s}_icp_nc_med", "{s}_acc", "{s}_comp", "{s}_overall",
                          "depth_absrel", "depth_d125", "depth_d103"],
              "vggt_rand10": ["{s}_acc", "{s}_comp", "{s}_overall", "{s}_acc_med", "{s}_comp_med",
                              "depth_absrel", "depth_d125", "depth_d103"]}


def eth3d_keys(rows):
    ks = []
    for setting, pats in ETH3D_KEYS.items():
        for p in pats:
            for s in ("point", "depthcam"):
                k = p.format(s=s)
                if k not in ks and any(r["setting"] == setting and k in r for r in rows):
                    ks.append((setting, k))
    return list(dict.fromkeys(ks))


def summarize_eth3d(rows, B=2000, seed=0):
    s = {"bootstrap": f"{B}x, scenes resampled (draws averaged within scene)"}
    for setting, k in eth3d_keys(rows):
        sc, v = eth3d_scene_values(rows, k, setting)
        lo, hi = bootstrap_ci(v, B, seed)
        s[f"{setting}/{k}"] = {"mean": float(v.mean()), "ci95": [lo, hi], "n_scenes": len(sc),
                               "n_samples": sum(r["setting"] == setting and k in r for r in rows)}
    s["fwd_s_per_sample"] = float(np.nanmean([r.get("fwd_s", np.nan) for r in rows]))
    return s


# ----------------------------------------------------------------------------- compare (paired)

LOWER_IS_BETTER = ("acc", "comp", "overall", "absrel")


def compare(fa, fb, B=2000, seed=0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return _compare(fa, fb, B, seed)


def _compare(fa, fb, B=2000, seed=0):
    A, Bj = json.load(open(fa)), json.load(open(fb))
    assert A["bench"] == Bj["bench"], "different benchmarks"
    ra, rb = A["rows"], Bj["rows"]
    res = {"a": fa, "b": fb, "bench": A["bench"], "metrics": {}}
    if A["bench"] in ("co3d", "co3d_val"):
        key = lambda r: (r["category"], r["seq"], tuple(r["ids"]))
        assert [key(r) for r in ra] == [key(r) for r in rb], "CO3D rows differ (subset / order)"
        pa, pb = co3d_metrics(ra), co3d_metrics(rb)
        (ba, how), (bb, _) = co3d_boot(ra, B, seed), co3d_boot(rb, B, seed)
        res["bootstrap"] = how
        diff = max(max(np.max(np.abs(np.asarray(x["r_err"]) - np.asarray(y["r_err"]))),
                       np.max(np.abs(np.asarray(x["t_err"]) - np.asarray(y["t_err"])))) for x, y in zip(ra, rb))
        res["max_abs_row_diff_deg"] = float(diff)
        for k in [f"auc{T}" for T in AUC_T] + ["rra30", "rta30"]:
            rel, relb = pb[k][0] / pa[k][0] - 1, bb[k] / ba[k] - 1
            res["metrics"][k] = {"a": float(pa[k][0]), "b": float(pb[k][0]), "rel_change": float(rel),
                                 "rel_ci95": [float(np.percentile(relb, 2.5)), float(np.percentile(relb, 97.5))],
                                 "worse_pct": float(-rel * 100)}
    else:
        rows_key = lambda r: (r["scene"], r["setting"], r["draw"], tuple(r["ids"]))
        assert sorted(map(rows_key, ra)) == sorted(map(rows_key, rb)), "ETH3D rows differ"
        diffs = []
        for setting, k in [x for x in eth3d_keys(ra) if x in set(eth3d_keys(rb))]:
            sa, va = eth3d_scene_values(ra, k, setting)
            sb, vb = eth3d_scene_values(rb, k, setting)
            assert sa == sb
            idx = np.random.default_rng(seed).integers(0, len(va), size=(B, len(va)))
            rel, relb = vb.mean() / va.mean() - 1, vb[idx].mean(1) / va[idx].mean(1) - 1
            sign = 1 if any(k.endswith(x) or f"_{x}_" in k for x in LOWER_IS_BETTER) else -1
            res["metrics"][f"{setting}/{k}"] = {"a": float(va.mean()), "b": float(vb.mean()), "rel_change": float(rel),
                                                "rel_ci95": [float(np.percentile(relb, 2.5)), float(np.percentile(relb, 97.5))],
                                                "worse_pct": float(sign * rel * 100)}
            diffs.append(float(np.max(np.abs(va - vb))))
        res["max_abs_scene_diff"] = max(diffs)
    return res


# ----------------------------------------------------------------------------- main

def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3"])
    ap.add_argument("--ckpt", default=None, help="full state dict (torch.save); default: released weights")
    ap.add_argument("--bench", default="co3d,eth3d", help="co3d, eth3d, co3d_val (val-CO3D, checkpoint selection) or a comma list")
    ap.add_argument("--out", default=None, help="output json; use {bench} when running several benchmarks")
    ap.add_argument("--co3d_subset", default=CO3D_SUBSET)
    ap.add_argument("--co3d_val_subset", default=CO3D_VAL_SUBSET)
    ap.add_argument("--eth3d_root", default=ETH3D_ROOT)
    ap.add_argument("--eth3d_draws", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="CO3D: first N sequences only (smoke)")
    ap.add_argument("--eth3d_scenes", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--compare", nargs=2, default=None, metavar=("A_JSON", "B_JSON"))
    a = ap.parse_args()

    if a.compare:
        res = compare(*a.compare, B=a.boot, seed=a.seed)
        print(json.dumps(res, indent=1))
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
        return

    import torch
    t_all = time.time()
    runner = (VGGTRunner if a.model == "vggt" else Pi3Runner)(a.ckpt)
    t_load = time.time() - t_all
    meta = {"model": a.model, "weights": runner.weights, "ckpt_sha256": sha256(a.ckpt) if a.ckpt else None,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "dtype": str(runner.dtype),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model_load_s": t_load, "argv": sys.argv}
    print(f"[eval_nonreg] {meta}", flush=True)
    for bench in a.bench.split(","):
        if bench in ("co3d", "co3d_val"):
            rows, info = run_co3d(runner, a.co3d_subset if bench == "co3d" else a.co3d_val_subset, a.limit)
            summ = summarize_co3d(rows, a.boot, a.seed)
        elif bench == "eth3d":
            rows, info = run_eth3d(runner, a.eth3d_root, a.eth3d_draws, a.seed,
                                   a.eth3d_scenes.split(",") if a.eth3d_scenes else None)
            summ = summarize_eth3d(rows, a.boot, a.seed)
        else:
            raise ValueError(bench)
        out = a.out.format(bench=bench) if a.out else f"nonreg_{a.model}_{bench}.json"
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        json.dump({"bench": bench, "meta": dict(meta, **info), "summary": summ, "rows": rows}, open(out, "w"))
        print(f"[eval_nonreg] {bench} -> {out} ({info['wall_s']:.0f}s)\n" +
              json.dumps({k: v for k, v in summ.items() if isinstance(v, dict) and "mean" in v}, indent=1), flush=True)


if __name__ == "__main__":
    main()
