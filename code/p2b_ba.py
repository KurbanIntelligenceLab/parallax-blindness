"""P2b (CPU): pose correction by bundle adjustment from a chosen track source, for VGGT and pi3 (p2b_infer.py outputs).

The BA step is VGGT's official one (demo_colmap.py --use_ba, as in vggt_ba_baseline.py): tracks in the 1024 px square
frame, model cameras and model 3D points as initialisation, batch_np_matrix_to_pycolmap(max_reproj_error = 8 px,
SIMPLE_PINHOLE, one camera per image), pycolmap.bundle_adjustment. Only the tracks change between sources:
  vgs   official VGGSfM tracks (aliked+sp, 8 query frames, fine tracking; computed once with VGGT's conf filter, reused
        for pi3), valid = vis > 0.2 (demo)
  raft  RAFT tracks from the query frames Q (patch centres), valid = forward-backward check
  trk   VGGT tracking head (internal; same forward pass), valid = vis > 0.2 (VGGT only)
  att   Pilot 2's attention correspondences (p2_attn_corr readout, 5 heads), valid = fb <= 1 patch & mass >= median
3D initialisation of a track = the model's camera point at its query pixel (depth unprojected with the model's K; pi3: fitted
K), mapped to the world with the model's camera of the query frame. Model grid (518) -> 1024 px: x * 1024 / 518 for
pixels and K (the demo's convention). Loss: 'l2' = pycolmap default (TRIVIAL, as the demo); 'cauchy' = robust variant
(Cauchy, scale 1 px). A failed BA (fewer than 64 inlier tracks in some frame) keeps the model cameras and is counted.
Output: one JSON line per (item, model, source, loss) with refined w2c, pair errors vs GT and timings.
Usage: p2b_ba.py --items F.json ... --infer DIR --out F.jsonl --model vggt|pi3 [--sources vgs,raft,trk] [--loss l2,cauchy]
"""
import argparse, json, os, sys, time, traceback
import numpy as np
import p2b_geom as G

R = "<project_root>"
VGGT_REPO = os.path.join(R, "code/third_party/vggt")
if VGGT_REPO not in sys.path:
    sys.path.insert(0, VGGT_REPO)
RES, LOAD = 518, 1024
SC = LOAD / RES


def bilinear(img, xy):
    H, W = img.shape[:2]
    x = np.clip(xy[:, 0], 0, W - 1.001); y = np.clip(xy[:, 1], 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ax, ay = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - ax) * (1 - ay) * img[y0, x0] + ax * (1 - ay) * img[y0, x0 + 1] + (1 - ax) * ay * img[y0 + 1, x0]
            + ax * ay * img[y0 + 1, x0 + 1])


def init_points(d, qframe, qxy518):
    """World points of the model at the query pixels."""
    E, K, D = d["E"], d["K"], d["depth"].astype(np.float64)
    X = np.zeros((len(qframe), 3))
    for f in np.unique(qframe):
        m = qframe == f
        Xc = bilinear(G.unproject(D[f], K[f]), qxy518[m])
        X[m] = G.cam_to_world(Xc, E[f])
    return X


def source_tracks(d, vg, src):
    """-> tracks [S,N,2] in 1024 px, masks [S,N], query frames, query pixels (518 grid)."""
    if src == "vgs":
        T, V, qf = vg["vgs_tracks"].astype(np.float64), vg["vgs_vis"].astype(np.float32) > 0.2, vg["vgs_qframe"].astype(int)
        return T, V, qf, vg["vgs_qxy1024"].astype(np.float64) / SC
    if src == "raft":
        T, V = d["raft_tracks"].astype(np.float64) * SC, d["raft_vis"].astype(bool)
        return T, V, d["raft_qframe"].astype(int), d["raft_qxy"].astype(np.float64)
    if src == "gt":
        return gt_tracks(d, it_cur)
    # internal readouts (trk = tracking head, att = Pilot 2 attention, ...): tracks + validity stored by p2b_infer
    T, V = d[f"{src}_tracks"].astype(np.float64) * SC, d[f"{src}_vis"]
    V = V.astype(bool) if V.dtype == bool else V.astype(np.float32) > 0.2
    return T, V, d[f"{src}_qframe"].astype(int), d[f"{src}_qxy"].astype(np.float64)


it_cur = None


def gt_tracks(d, it, occ_tol=0.05):
    """Oracle tracks (harness sanity check, benchmarks with GT depth): the query frames' patch centres (raft_qxy) lifted
    with GT depth + GT cameras and projected into every frame; visible = in front, inside, GT-depth occlusion check."""
    from p2b_eval import load_gt
    Dg, Kg, Eg = load_gt(it)
    Hg, Wg = Dg.shape[1:]
    box = d["box"]; S = len(Dg)
    qf, qxy = d["raft_qframe"].astype(int), d["raft_qxy"].astype(np.float64)
    T = np.full((S, len(qf), 2), np.nan); V = np.zeros((S, len(qf)), bool)
    for f in np.unique(qf):
        m = np.nonzero(qf == f)[0]
        b = box[f]
        u = (qxy[m, 0] + 0.5 - b[0]) * Wg / (b[2] - b[0]) - 0.5; v = (qxy[m, 1] + 0.5 - b[1]) * Hg / (b[3] - b[1]) - 0.5
        ui, vi = np.clip(np.round(u).astype(int), 0, Wg - 1), np.clip(np.round(v).astype(int), 0, Hg - 1)
        z = Dg[f][vi, ui]
        ok = z > 0
        Xw = G.cam_to_world(np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(Kg[f]).T * z[:, None], Eg[f])
        for k in range(S):
            p, zk = G.project(G.world_to_cam(Xw, Eg[k]), Kg[k])
            ins = ok & (zk > 1e-6) & (p[:, 0] >= 0) & (p[:, 0] <= Wg - 1) & (p[:, 1] >= 0) & (p[:, 1] <= Hg - 1)
            if k != f:
                pi = np.clip(np.round(p[ins]).astype(int), 0, [Wg - 1, Hg - 1])
                dk = Dg[k][pi[:, 1], pi[:, 0]]
                vis = (dk > 0) & (np.abs(dk - zk[ins]) < occ_tol * zk[ins])
                ins[np.nonzero(ins)[0][~vis]] = False
            bk = box[k]
            xm = bk[0] + (p[:, 0] + 0.5) * (bk[2] - bk[0]) / Wg - 0.5; ym = bk[1] + (p[:, 1] + 0.5) * (bk[3] - bk[1]) / Hg - 0.5
            T[k, m] = np.stack([xm, ym], -1) * SC; V[k, m] = ins
    return T, V, qf, qxy


def run_ba(d, T, V, qf, qxy, loss):
    import pycolmap
    from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap
    S = T.shape[0]
    X = init_points(d, qf, qxy)
    V = V & np.isfinite(T).all(-1) & np.isfinite(X).all(1)[None]
    T = np.nan_to_num(T, nan=-1e4); X = np.nan_to_num(X)
    Kb = d["K"].copy(); Kb[:, :2, :] *= SC
    rec, valid = batch_np_matrix_to_pycolmap(X, d["E"].astype(np.float64), Kb, T, np.array([LOAD, LOAD]), masks=V,
                                             max_reproj_error=8.0, shared_camera=False, camera_type="SIMPLE_PINHOLE")
    if rec is None:
        return None, {"status": "fail_build"}
    opts = pycolmap.BundleAdjustmentOptions()
    if loss == "cauchy":
        opts.loss_function_type = pycolmap.LossFunctionType.CAUCHY; opts.loss_function_scale = 1.0
    t0 = time.time()
    pycolmap.bundle_adjustment(rec, opts)
    Eo = np.stack([np.asarray(rec.images[k + 1].cam_from_world.matrix(), float)[:3] for k in range(S)])
    fo = np.array([rec.cameras[rec.images[k + 1].camera_id].params[0] / SC for k in range(S)])
    return Eo, {"status": "ok", "n_tracks_valid": int(valid.sum()), "t_ba": time.time() - t0, "focal518": fo.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--infer", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--sources", default="vgs,raft,trk,att"); ap.add_argument("--loss", default="l2,cauchy")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--only", default="")
    ap.add_argument("--rv", default="", help="p2b_robust.py output dir: adds 'rv' (RobustVGGT rerun on kept views) and "
                    "'base_kept' (base cameras, same kept views) rows, errors over kept pairs only")
    ap.add_argument("--pin", type=int, default=0, help="pin this process to PIN cores of the job's cpuset (by shard index)")
    a = ap.parse_args()
    k_, n_ = map(int, a.shard.split("/"))
    if a.pin:                                  # ceres spawns hardware_concurrency threads: confine them to our cores
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, cores[(k_ * a.pin) % len(cores):(k_ * a.pin) % len(cores) + a.pin])
    items = [it for f in a.items for it in json.load(open(f))]
    if a.only:
        items = [it for it in items if a.only in it["id"]]
    items = items[k_::n_]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l); done.add((r["id"], r["source"], r["loss"]))
    fo = open(a.out, "a")
    t0 = time.time()
    for n, it in enumerate(items):
        p = os.path.join(a.infer, a.model, it["id"] + ".npz")
        pv = os.path.join(a.infer, "vggt", it["id"] + ".npz")
        if not os.path.exists(p):
            continue
        d = dict(np.load(p, allow_pickle=True))
        vg = d if a.model == "vggt" else (dict(np.load(pv, allow_pickle=True)) if os.path.exists(pv) else {})
        gt = np.asarray(it["gt_w2c"], np.float64)
        global it_cur
        it_cur = it
        jobs = [("base", "none")] + [(s, l) for s in a.sources.split(",") for l in a.loss.split(",") if s]
        prv = os.path.join(a.rv, it["id"] + ".npz") if a.rv else ""
        if prv and os.path.exists(prv) and (it["id"], "rv", "none") not in done:
            z = np.load(prv); kp = z["rv_keep"].astype(bool)
            for src, Ek in (("rv", z["E_kept"]), ("base_kept", d["E"][kp])):
                re, te = G.rel_pose_errors_np(Ek, gt[kp])
                fo.write(json.dumps({"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"],
                                     "model": a.model, "source": src, "loss": "none", "status": "ok",
                                     "n_rejected": int((~kp).sum()), "keep": kp.tolist(), "r_err": re.tolist(),
                                     "t_err": te.tolist(), "auc30": G.auc(re, te, 30), "auc5": G.auc(re, te, 5)}) + "\n")
            fo.flush()
        for src, loss in jobs:
            if (it["id"], src, loss) in done:
                continue
            rec = {"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"], "model": a.model,
                   "source": src, "loss": loss}
            try:
                if src == "base":
                    Eo, info = d["E"], {"status": "ok"}
                elif (src == "vgs" and "vgs_tracks" not in vg) or (src == "gt" and it.get("depth") is None) or \
                        (src not in ("vgs", "raft", "gt") and f"{src}_tracks" not in d):
                    continue
                else:
                    T, V, qf, qxy = source_tracks(d, vg, src)
                    t1 = time.time()
                    Eo, info = run_ba(d, T, V, qf, qxy, loss)
                    info["t_total"] = time.time() - t1
                    if Eo is None:
                        Eo = d["E"]
            except Exception as e:
                Eo, info = d["E"], {"status": "error", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
                traceback.print_exc()
            re, te = G.rel_pose_errors_np(Eo, gt)
            rec.update(info); rec.update(w2c=np.asarray(Eo).tolist(), r_err=re.tolist(), t_err=te.tolist(),
                                         auc30=G.auc(re, te, 30), auc5=G.auc(re, te, 5))
            fo.write(json.dumps(rec) + "\n"); fo.flush()
        if n % 20 == 0:
            print(f"  {n}/{len(items)} {it['id']} {time.time() - t0:.0f}s", flush=True)
    print("[p2b_ba] done", flush=True)


if __name__ == "__main__":
    main()
