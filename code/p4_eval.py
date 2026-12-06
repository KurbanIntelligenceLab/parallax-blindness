"""P4 (CPU): per-reference metrics of the reference-frame sweep (p4_infer.py outputs).

Per item, model and reference r (row 'per_ref' lists, index = reference):
  pose   all pairs i<j: rotation and translation-direction errors (p2b_geom.rel_pose_errors_np, = eval_nonreg / VGGT
         test_co3d.py); item AUC@30 / AUC@5; the raw pair errors are kept for pooled (CO3D: per-category) AUC.
  recon  (items with GT depth) predicted depth unprojected with predicted K, E at the GT pixels (p2b_eval.grid_map on the
         half-resolution storage grid), all GT-valid pixels; Umeyama Sim(3) on all correspondences, Acc / Comp / overall
         (means, m) as eval_nonreg vggt_rand10; kf5 items also with point-to-point ICP (thr 0.1 m; DTU, in mm: 100, as pi3 mv_recon/eval.py) and normal
         consistency, the pi3 mv_recon protocol (eval_nonreg.icp_point_to_point / estimate_normals).
  depth  AbsRel with one median scale per item (eval_nonreg.depth_metrics).
Usage: p4_eval.py --items F.json [...] --infer DIR --model M --out rows.jsonl [--workers 8] [--sub 2]
"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np

import p2b_geom as G
from p2b_eval import load_gt as load_gt_p2b, grid_map, samp_bil

DTU_STRIDE = 4


def load_gt(it):
    """p2b_eval.load_gt plus DTU (p4_items.py): masked depth at stride DTU_STRIDE, K scaled to that grid."""
    if it["depth"]["kind"] != "dtu":
        return load_gt_p2b(it)
    import cv2
    D = []
    for f, mf in zip(it["depth"]["files"], it["depth"]["masks"]):
        d = np.nan_to_num(np.load(f).astype(np.float32), nan=0.0)
        m = (cv2.imread(mf, cv2.IMREAD_UNCHANGED) / 255.0 > 0.5).astype(np.float32)
        m = cv2.resize(m, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST)
        m = cv2.erode(m, np.ones((10, 10), np.uint8), iterations=1)
        D.append((d * m)[::DTU_STRIDE, ::DTU_STRIDE])
    K = np.array(it["gt_K"], np.float64).copy()
    K[:, :2] /= DTU_STRIDE
    return np.stack(D), K, G.to_h(np.array(it["gt_w2c"]))


def item_points(it, d, r, Dg, Kg, Eg, sub):
    """GT world points and predicted world points (depth x K x E of reference run r) at every sub-th GT-valid pixel."""
    S = int(d["S"]); box = d["box"] / 2.0                      # storage grid is half the model grid
    Hg, Wg = Dg.shape[1:]
    GP, PP, PD, GD = [], [], [], []
    for s in range(S):
        x, y = grid_map(box[s], Hg, Wg)
        m = Dg[s] > 0
        if sub > 1:
            mm = np.zeros_like(m); mm[::sub, ::sub] = True; m &= mm
        v, u = np.mgrid[0:Hg, 0:Wg]
        GP.append(G.cam_to_world(np.stack([u[m], v[m], np.ones(m.sum())], -1) @ np.linalg.inv(Kg[s]).T * Dg[s][m][:, None], Eg[s]))
        z = samp_bil(d["depth"][r, s].astype(np.float64), x[m], y[m])
        xm, ym = 2 * x[m] + 0.5, 2 * y[m] + 0.5                 # storage -> model-grid pixel coordinates
        Xc = np.stack([xm, ym, np.ones(m.sum())], -1) @ np.linalg.inv(d["K"][r, s]).T * z[:, None]
        PP.append(G.cam_to_world(Xc, d["E"][r, s])); PD.append(z); GD.append(Dg[s][m])
    return np.concatenate(GP), np.concatenate(PP), PD, GD


def recon(P, Gp, icp=False, icp_thr=0.1):
    from scipy.spatial import cKDTree
    import eval_nonreg as EN
    ok = np.isfinite(P).all(1)
    P, Gp = P[ok], Gp[ok]
    c, Rm, t = G.umeyama_sim3(P, Gp)
    P = c * P @ Rm.T + t
    tg = cKDTree(Gp)
    acc = tg.query(P, workers=1)[0]; comp = cKDTree(P).query(Gp, workers=1)[0]
    o = {"acc": float(acc.mean()), "comp": float(comp.mean()), "acc_med": float(np.median(acc)), "comp_med": float(np.median(comp))}
    o["overall"] = 0.5 * (o["acc"] + o["comp"])
    if icp:
        P2, _, _, _ = EN.icp_point_to_point(P, Gp, icp_thr, tree=tg)
        tp = cKDTree(P2)
        Pn, Gn = EN.estimate_normals(P2, tree=tp), EN.estimate_normals(Gp, tree=tg)
        a2, n1 = EN.nn_dist(P2, Gp, Pn, Gn, tree=tg); c2, n2 = EN.nn_dist(Gp, P2, Gn, Pn, tree=tp)
        o.update(icp_acc=float(a2.mean()), icp_comp=float(c2.mean()), icp_nc=float(0.5 * (n1.mean() + n2.mean())))
        o["icp_overall"] = 0.5 * (o["icp_acc"] + o["icp_comp"])
    return o


def absrel(PD, GD):
    s = np.median(np.concatenate(GD)) / np.median(np.concatenate(PD))
    return float(np.mean([np.mean(np.abs(s * p - g) / g) for p, g in zip(PD, GD) if len(g)]))


def eval_item(args):
    it, path, sub = args
    d = dict(np.load(path, allow_pickle=True))
    R = len(d["refs"]); gt = np.array(it["gt_w2c"])
    row = {k: it[k] for k in ("id", "bench", "setting", "group")}
    row.update(S=int(d["S"]), refs=d["refs"].tolist(), fwd_s=d["fwd_s"].tolist())
    for k in ("attn", "attnm", "conf_mean"):
        if k in d:
            row[k] = np.nan_to_num(d[k].astype(np.float64), nan=-1).tolist()
    if "da3_pick" in d:
        row["da3_pick"] = int(d["da3_pick"])
    pr = {}
    re_all, te_all = [], []
    for r in range(R):
        re, te = G.rel_pose_errors_np(d["E"][r], gt)
        re_all.append(re.tolist()); te_all.append(te.tolist())
        pr.setdefault("auc30", []).append(100 * G.auc(re, te, 30)); pr.setdefault("auc5", []).append(100 * G.auc(re, te, 5))
        pr.setdefault("pose_med", []).append(float(np.median(np.maximum(re, te))))
    if it.get("depth") is not None:
        Dg, Kg, Eg = load_gt(it)
        row["conf_view"] = []
        for r in range(R):
            Gp, P, PD, GD = item_points(it, d, r, Dg, Kg, Eg, sub)
            for k, v in recon(P, Gp, icp=(it["setting"] == "kf5"), icp_thr=(100.0 if it["bench"] == "dtu" else 0.1)).items():
                pr.setdefault(k, []).append(v)
            pr.setdefault("absrel", []).append(absrel(PD, GD))
            row["conf_view"].append(d["conf"][r].astype(np.float32).reshape(row["S"], -1).mean(1).tolist())
    row["per_ref"] = pr; row["r_err"] = re_all; row["t_err"] = te_all
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--infer", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sub", type=int, default=2)
    a = ap.parse_args()
    items = [it for f in a.items for it in json.load(open(f))]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    todo = [(it, os.path.join(a.infer, a.model, it["id"] + ".npz"), a.sub) for it in items if it["id"] not in done]
    todo = [t for t in todo if os.path.exists(t[1])]
    print(f"[p4_eval] {a.model}: {len(todo)} items", flush=True)
    with Pool(a.workers) as pool, open(a.out, "a") as f:
        for n, row in enumerate(pool.imap_unordered(eval_item, todo)):
            row["model"] = a.model
            f.write(json.dumps(row) + "\n"); f.flush()
            if n % 20 == 0:
                print(f"  {n}/{len(todo)} {row['id']}", flush=True)


if __name__ == "__main__":
    main()
