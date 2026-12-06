"""N1/N2 per-sequence signals (CPU) from the outputs of n1_infer.py (base + perturbations), n1_raft.py (measured motion) and
refine_ba.py (decision-free RBA-select fields, shrunk by n1_shrink.py). One JSON row per sequence and model.

Self-checks (each with its direction fixed BEFORE any result; the score is oriented so that higher = "more print-like"
under the natural reading "a model that is wrong is less confident / less self-consistent"):
  conf       mean model confidence over all frames and pixels                              score = -mean
  conf_rel   mean confidence of frame 0 inside the model's own relief region: pixels whose inverse depth departs from
             the model's layout plane (refine_ba.frame0_grid: affine fit on the central 80 %) by more than the median
             departure (the half of the frame where the model draws its relief)                  score = -mean
  mv         VERA-style multi-view depth consistency: every ordered view pair (i, j), view i's depth (stride-4 grid)
             lifted with the model's own focal and cameras into view j, |z_j - D_j(x_j)| / D_j(x_j); median per pair,
             mean over pairs                                                                    score = +
  pm         (VGGT) point head vs depth head + camera head: mean over frames of the per-frame median |P_point - P_depth| / z
  reo_d/c/r  re-ordering dispersion (ReVar3R-style; n1_infer): log-depth std, camera-centre dispersion / depth, rotation (deg)
  noi_d/c/r  input-noise dispersion (pi3, pi3x; VGGT cross-check), same summaries                score = +
  raft       reprojection residual of the model's own depth + cameras + focal against measured RAFT motion: at the
             textured flow-valid frame-0 points of n1_raft, |x_k(RAFT) - x_k(implied)| (px, 518 grid); median per frame,
             mean over frames                                                                  score = +
  attn       (VGGT, pi3) the model's own attention matches (layer 15 head 8; P2 filter: window mass >= per-frame median
             and forward-backward check <= 1 patch) vs its implied motion at the patch centres; same summary  score = +
Competing hypotheses on the same RAFT motion (refine_ba fields of this model's own run):
  lr0        LR0 = the plane-vs-relief deviance of RBA-select, ungated                         score = +
  rba_rule   R9's detection score of the frozen rule: LR0 where the final gate (F9 fit check, c = 0) is open, LR0 >= LR-1
             and the largest 3x3 region gain < 0.3, else -inf                                  score = +
  cls_rH     classical: RAFT homography RANSAC inlier ratio (cls_stats, frame of largest rotation misfit), ungated
  cls_rH_g   the same with RBA's gate (gate closed -> -inf)
N2 (camera compensation, fit to the images):
  t_pred     |C_{S-1} - C_0| / median depth of frame 0, from the model's cameras (scale-free); t_gt the same from the GT
             cameras and GT depth; ratio = t_pred / t_gt. Also per k = 1..S-1 (t_pred_k, t_gt_k) and rotation angles.
  raft / raft_rel  the residual above, and the residual over the median measured motion |x_k - x_0| (per frame, then mean)
Usage: n1_signals.py --model vggt --n1 $S/n1 --pairs $S/n1/lists/test_pairs.json [dev_pairs.json] --out rows.jsonl [--shard k/n]"""
import argparse, json, os
import numpy as np
from refine_mc import quat_to_R
from refine_ba import frame0_grid
from p2_common import patch_centres, bilinear

LAM_MAX, MIN_PTS, TAU = 0.3, 100, 5000.0


def key_of(sd):
    return sd.rstrip("/").replace("/", "__")[-180:]


def cams(z):
    """cam2world rotations [S,3,3] and centres [S,3] of a run_models-format output."""
    return np.stack([quat_to_R(q.astype(np.float64)) for q in z["cam_quats"]]), z["cam_trans"].astype(np.float64)


def project(z, i, j, xy, fsc=1.0):
    """Points xy (px, model grid of view i) with view i's depth -> pixel in view j, depth z_j there (model's own cameras)."""
    D = z["depth_z"].astype(np.float64); S, h, w = D.shape
    f = z["focal_px"].astype(np.float64) * fsc; c = np.array([(w - 1) / 2, (h - 1) / 2])
    R, C = cams(z)
    d = bilinear(D[i], xy)
    X = np.c_[(xy - c) / f[i], np.ones(len(xy))] * d[:, None]
    Xw = X @ R[i].T + C[i]
    Xj = (Xw - C[j]) @ R[j]
    xj = f[j] * Xj[:, :2] / Xj[:, 2:3] + c
    return xj, Xj[:, 2], d


def mv_consistency(z, step=4):
    D = z["depth_z"].astype(np.float64); S, h, w = D.shape
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]; xy = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
    vals = []
    for i in range(S):
        for j in range(S):
            if i == j:
                continue
            xj, zj, d = project(z, i, j, xy)
            ins = (xj[:, 0] >= 0) & (xj[:, 0] <= w - 1) & (xj[:, 1] >= 0) & (xj[:, 1] <= h - 1) & (zj > 0) & np.isfinite(d)
            if ins.sum() < 50:
                continue
            dj = bilinear(D[j], xj[ins])
            r = np.abs(zj[ins] - dj) / dj
            vals.append(np.nanmedian(r))
    return float(np.mean(vals)) if vals else np.nan


def implied_518(z, xy518, k):
    """Implied position in frame k (518 px grid) of frame-0 points given on the 518 grid, from the model's own outputs
    (any model resolution: coordinates mapped by pixel-centre scaling)."""
    res = z["depth_z"].shape[1]; sc = res / 518.0
    xym = (xy518 + 0.5) * sc - 0.5
    xk, zk, d = project(z, 0, k, xym)
    out = (xk + 0.5) / sc - 0.5
    out[~((zk > 0) & np.isfinite(d))] = np.nan
    return out


def residual_summary(z, matches):
    """matches: list over k of (p0 [n,2], p1 [n,2]) on the 518 grid -> mean over frames of the median residual (px) and of
    the median residual / median measured motion."""
    r, rr = [], []
    for k, (p0, p1) in enumerate(matches, start=1):
        if p0 is None or len(p0) < 30:
            continue
        xh = implied_518(z, p0, k)
        e = np.linalg.norm(p1 - xh, axis=1)
        if np.isfinite(e).sum() < 30:
            continue
        r.append(np.nanmedian(e)); rr.append(np.nanmedian(e) / max(np.median(np.linalg.norm(p1 - p0, axis=1)), 1e-3))
    return (float(np.mean(r)) if r else np.nan), (float(np.mean(rr)) if rr else np.nan)


def gt_motion(sd):
    m = json.load(open(os.path.join(sd, "meta.json")))
    D = np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float64)
    zmed = float(np.median(D[np.isfinite(D) & (D > 0)]))
    Rc = [np.array(c["R_cw"]) for c in m["cams"]]; tc = [np.array(c["t_cw"]) for c in m["cams"]]
    C = [-R.T @ t for R, t in zip(Rc, tc)]
    t = [float(np.linalg.norm(C[k] - C[0]) / zmed) for k in range(1, len(C))]
    rot = [float(np.degrees(np.arccos(np.clip((np.trace(Rc[k] @ Rc[0].T) - 1) / 2, -1, 1)))) for k in range(1, len(C))]
    return t, rot, m


def model_motion(z):
    R, C = cams(z)
    D0 = z["depth_z"][0].astype(np.float64); zmed = float(np.median(D0[np.isfinite(D0) & (D0 > 0)]))
    t = [float(np.linalg.norm(C[k] - C[0]) / zmed) for k in range(1, len(C))]
    rot = [float(np.degrees(np.arccos(np.clip((np.trace(R[k].T @ R[0]) - 1) / 2, -1, 1)))) for k in range(1, len(C))]
    return t, rot


def relief_conf(z):
    D0, f0, c, U, V, rho0, pc = frame0_grid({k: z[k] for k in z.files})
    dev = np.abs(rho0 - (pc[0] * U + pc[1] * V + pc[2]))
    m = np.isfinite(dev) & (D0 > 0)
    reg = m & (dev > np.median(dev[m]))
    return float(z["conf"][0].astype(np.float64)[reg].mean())


def rba_fields(zr, zb):
    """Final-rule gate (F9, c = 0) and the detection scores of the frozen rule from refine_ba's small fields."""
    import f9_fitcheck as f9
    info = np.full((1, 9, 4), np.nan); ri = np.asarray(zr["rba_info"], np.float64).reshape(-1, 4); info[0, :len(ri)] = ri
    reg = np.full((1, 9, 2), np.nan)
    if "rba_regions" in zr.files:
        rg = np.asarray(zr["rba_regions"], np.float64).reshape(-1, 2); reg[0, :len(rg)] = rg[:9]
    _, rot = model_motion(zb)
    rr = np.full((1, 9), np.nan); rr[0, :len(rot)] = rot
    T = {"info": info, "regions": reg, "focal": np.array([float(zb["focal_px"][0])]), "cam_rot": rr}
    g = bool(f9.gate_f9(T, 0.0)[0][0])
    hyp = np.asarray(zr["rba_hyp"], np.float64) if "rba_hyp" in zr.files else np.full(8, np.nan)
    lr0, lrm = hyp[5], hyp[6]
    lam, n = reg[0, :, 0], reg[0, :, 1]
    ok = n >= MIN_PTS
    rmax = np.where(ok, lam, -np.inf).max() if ok.any() else np.nan
    score = lr0 if (g and np.isfinite(lr0) and lr0 >= lrm and rmax < LAM_MAX) else -np.inf
    out = {"gate": g, "lr0": float(lr0), "lrm": float(lrm), "rmax": float(rmax), "rba_rule": float(score),
           "flat": bool(g and lr0 > TAU and lr0 >= lrm and rmax < LAM_MAX)}
    cs = np.asarray(zr["cls_stats"], np.float64).reshape(-1, 6) if "cls_stats" in zr.files else None
    if cs is not None and len(cs):
        k = int(np.nanargmax(np.where(np.isnan(ri[:, 1]), -1, ri[:, 1])))
        rH = cs[k, 0]
        out["cls_rH"] = float(rH) if np.isfinite(rH) else -np.inf
        out["cls_rH_g"] = out["cls_rH"] if g else -np.inf
        out["cls_opf"] = float(-cs[k, 5]) if np.isfinite(cs[k, 5]) else -np.inf
    out["rba_gpu"] = str(zr["gpu"]) if "gpu" in zr.files else ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--n1", required=True)
    ap.add_argument("--pairs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stim", default="<project_root>/stimuli/f1_ood_v2_rn")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k_, n_ = map(int, a.shard.split("/"))
    items = []
    for pf in a.pairs:
        sp = "dev" if "dev" in os.path.basename(pf) else "test"
        items += [dict(r, split=sp, cls=c, seq=f"{a.stim}/traj/{c}/s{r['s']:.4f}/{r['item']}") for r in json.load(open(pf)) for c in ("print", "scene")]
    items = items[k_::n_]
    xy0 = patch_centres(518)
    with open(a.out, "w") as fo:
        for it in items:
            key = key_of(it["seq"])
            fb, fp = f"{a.n1}/base/{a.model}/{key}.npz", f"{a.n1}/pert/{a.model}/{key}.npz"
            if not (os.path.exists(fb) and os.path.exists(fp)):
                continue
            zb, zp = np.load(fb), np.load(fp, allow_pickle=True)
            row = {**{k: it[k] for k in ("set", "item", "s", "rel", "scene", "split", "cls")}, "model": a.model, "gpu": str(zb["gpu"])}
            row["conf"] = -float(zb["conf"].astype(np.float64).mean())
            row["conf_rel"] = -relief_conf(zb)
            row["mv"] = mv_consistency(zb)
            for pre in ("reo", "noi"):
                if f"{pre}_dstd" in zp.files:
                    row[f"{pre}_d"], row[f"{pre}_c"], row[f"{pre}_r"] = (float(zp[f"{pre}_{x}"]) for x in ("dstd", "cdisp", "rdisp"))
            if "pm_f" in zp.files:
                row["pm"] = float(np.nanmean(zp["pm_f"]))
            fr = f"{a.n1}/raft/{key}.npz"
            if os.path.exists(fr):
                zf = np.load(fr)
                mt = [(zf[f"p0_{k}"].astype(np.float64), zf[f"p1_{k}"].astype(np.float64)) if f"p0_{k}" in zf.files else (None, None)
                      for k in range(1, int(zf["n_frames"]))]
                row["raft"], row["raft_rel"] = residual_summary(zb, mt)
            if "attn_pos" in zp.files and zb["depth_z"].shape[1] == 518:
                pos, mass, bwd = zp["attn_pos"].astype(np.float64), zp["attn_mass"].astype(np.float64), zp["attn_bwd"]
                ok = (mass >= np.quantile(mass, 0.5, axis=1, keepdims=True)) & (bwd <= 1)
                r = []
                for k in range(1, pos.shape[0] + 1):
                    xh = implied_518(zb, xy0, k); e = np.linalg.norm(pos[k - 1] - xh, axis=1)[ok[k - 1]]
                    if np.isfinite(e).sum() >= 30:
                        r.append(np.nanmedian(e))
                row["attn"] = float(np.mean(r)) if r else np.nan
            frb = f"{a.n1}/rba/{a.model}/{key}.npz"
            if os.path.exists(frb):
                row.update(rba_fields(np.load(frb, allow_pickle=True), zb))
            tg, rg, _ = gt_motion(it["seq"]); tp, rp = model_motion(zb)
            row.update(t_gt=tg[-1], t_pred=tp[-1], ratio=tp[-1] / tg[-1] if tg[-1] > 0 else np.nan,
                       t_gt_k=tg, t_pred_k=tp, rot_gt_k=rg, rot_pred_k=rp)
            fo.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
