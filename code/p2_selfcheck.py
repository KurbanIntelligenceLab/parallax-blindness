"""P2 dense self-check: does the model's own cross-view matching disagree with its own predicted geometry where that
geometry is wrong? Training-free, per frame-0 patch centre.

For each frame-0 patch centre x (37x37 grid at 518 px) and frame k: the displacement the model's OWN depth, cameras and
focal imply, x_hat_k = pi_k(R_k D0(x) K0^-1 x + t_k) (relative cameras as refine_ba builds them), against a match x_k:
  attn  : the attention readout (p2_attn_corr.py npz, given readout index; points with low window mass or a failed
          forward-backward check are dropped)
  track : VGGT's own tracking head (p2_track.py; vis >= 0.5)
  raft  : external RAFT flow (p2_raft_ref.py; forward-backward consistent) -- the external upper reference
Score per patch = median over frames of |x_k - x_hat_k| (px). Baselines from the model alone: -confidence (frame 0),
and multi-view depth consistency (VERA-style raw signal): |z_k(X) - D_k(x_hat_k)| / D_k(x_hat_k), median over k.
Targets: per-patch frame-0 depth error |s D0 - D_gt| / D_gt (one median scale per frame). Metrics per sequence:
AUSE (sparsification error area, lower is better, vs the oracle that removes the largest errors first), and Spearman
correlation of score and error; per sequence the mean score as a print detector (AUROC print vs scene, by s).
"""
import argparse, glob, json, os
import numpy as np
from scipy.stats import spearmanr, rankdata
from refine_mc import quat_to_R
from p2_common import patch_centres, bilinear, seq_info

FR = np.linspace(0, 0.9, 19)


def sparsification(score, err):
    """Mean error of the kept points as the most-uncertain fraction is removed; curve and the oracle's."""
    o_s, o_e = np.argsort(-score), np.argsort(-err)
    n = len(err); cur, ora = [], []
    for f in FR:
        k = int(round(f * n))
        cur.append(err[o_s[k:]].mean()); ora.append(err[o_e[k:]].mean())
    return np.array(cur), np.array(ora)


def implied(z, xy0):
    D = z["depth_z"].astype(np.float64); S, h, w = D.shape
    wm = float(z["res"]); fpx = z["focal_px"].astype(np.float64) * w / wm
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    d0 = bilinear(D[0], xy0)
    X = np.c_[(xy0 - c) / fpx[0], np.ones(len(xy0))] * d0[:, None]
    Rm = [quat_to_R(q) for q in z["cam_quats"].astype(np.float64)]
    out, mvc = [], []
    for k in range(1, S):
        Rk = Rm[k].T @ Rm[0]; tk = Rm[k].T @ (z["cam_trans"][0] - z["cam_trans"][k])
        Xk = X @ Rk.T + tk
        xy = fpx[k] * Xk[:, :2] / Xk[:, 2:3] + c
        dk = bilinear(D[k], np.clip(xy, 0, w - 1.001))
        inside = (xy[:, 0] >= 0) & (xy[:, 0] <= w - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= h - 1) & (Xk[:, 2] > 0)
        out.append(np.where(inside[:, None], xy, np.nan)); mvc.append(np.where(inside, np.abs(Xk[:, 2] - dk) / dk, np.nan))
    return d0, np.stack(out), np.stack(mvc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attn_dir", required=True); ap.add_argument("--track_dir", default=None); ap.add_argument("--raft_dir", default=None)
    ap.add_argument("--readout_l", type=int, default=0); ap.add_argument("--readout_m", type=int, default=0)
    ap.add_argument("--mass_q", type=float, default=0.5); ap.add_argument("--max_bwd", type=float, default=1)
    ap.add_argument("--refit", nargs="*", default=[], help="name=glob of p2_rba_attn.py JSONL: residual after the model-depth "
                    "(lam 1) camera refit to that source's matches (names: attn, track, raft)")
    ap.add_argument("--list", default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.attn_dir, "*.npz")))
    if a.list:
        keep = {l.strip().rstrip("/").replace("/", "__")[-180:] for l in open(a.list) if l.strip()}
        files = [f for f in files if os.path.basename(f)[:-4] in keep]
    xy0 = patch_centres(518)
    refit = {}
    for sg in a.refit:
        nm, g = sg.split("=", 1)
        refit[nm] = {r["seq"]: r for ff in sorted(glob.glob(g)) for r in map(json.loads, open(ff)) if "hyp_cams" in r}
    from refine_ba import frame0_grid, residuals
    rows = []
    for f in files:
        z = np.load(f, allow_pickle=True); sd = str(z["seq_dir"]); inf = seq_info(sd)
        d0, xh, mvc = implied(z, xy0)
        gt = bilinear(np.load(os.path.join(sd, "gt_depth.npz"))["depth"][0].astype(np.float64), xy0)
        conf = bilinear(z["conf"][0].astype(np.float64) + 1e3, xy0) - 1e3
        m_ok = np.isfinite(gt) & (gt > 1e-4) & np.isfinite(d0) & (d0 > 0)
        if m_ok.sum() < 200:
            continue
        s = np.median(gt[m_ok] / d0[m_ok]); err = np.abs(s * d0 - gt) / gt
        matches = {}
        pos = z["pos"].astype(np.float64)[a.readout_l, a.readout_m]
        mass = z["mass"].astype(np.float64)[a.readout_l, a.readout_m]; bwd = z["bwd"][a.readout_l, a.readout_m]
        ok = (mass >= np.quantile(mass, a.mass_q, axis=1, keepdims=True)) & (bwd <= a.max_bwd)
        matches["attn"] = np.where(ok[..., None], pos, np.nan)
        matches["attn_all"] = pos
        b = os.path.basename(f)
        if a.track_dir and os.path.exists(os.path.join(a.track_dir, b)):
            zt = np.load(os.path.join(a.track_dir, b)); matches["track"] = np.where((zt["vis"] >= 0.5)[..., None], zt["pos"], np.nan)
        if a.raft_dir and os.path.exists(os.path.join(a.raft_dir, b)):
            zr = np.load(os.path.join(a.raft_dir, b)); matches["raft"] = np.where(zr["ok"][..., None], zr["pos"], np.nan)
        scores = {"neg_conf": -conf, "mv_depth": np.nanmedian(mvc, 0)}
        for nm, RR in refit.items():
            r = RR.get(sd)
            if r is None or nm not in matches:
                continue
            zz = dict(z); D0g, f0, c, U, V, rho0, pc = frame0_grid(zz)
            u = (xy0[:, 0] - c[0]) / f0; v = (xy0[:, 1] - c[1]) / f0; r0 = bilinear(rho0, xy0)
            hp = r["hyp_params"]["1.0"]; cams = np.array(r["hyp_cams"]["1.0"])
            p = np.r_[hp[0], hp[1], hp[2], np.log(hp[3]), cams.ravel()]
            res = np.full((len(r["frames"]), len(xy0)), np.nan)
            for j, k in enumerate(r["frames"]):
                mk = matches[nm][k]; m = np.all(np.isfinite(mk), 1) & np.isfinite(r0)
                if m.sum() < 10:
                    continue
                data = [(u[m], v[m], r0[m], pc[0] * u[m] + pc[1] * v[m] + pc[2], mk[m], f0, c)]
                pj = np.r_[p[:4], cams[j]]
                rr = residuals(pj, data, 1, {"lam_sd": 1, "fs_sd": 1, "w": 0})[:-2]
                n = m.sum(); res[j, m] = np.hypot(rr[:n], rr[n:2 * n])
            scores[f"refit_{nm}"] = np.nanmedian(res, 0)
        for name, mt in matches.items():
            scores[name] = np.nanmedian(np.linalg.norm(mt - xh, axis=-1), 0)
        row = {"seq": sd, **inf, "n": int(m_ok.sum()), "err_mean": float(err[m_ok].mean())}
        for name, sc in scores.items():
            m = m_ok & np.isfinite(sc)
            row[f"mean_{name}"] = float(np.nanmean(sc[m_ok])) if np.isfinite(sc[m_ok]).any() else np.nan
            if m.sum() < 200:
                continue
            cur, ora = sparsification(sc[m], err[m])
            row[f"ause_{name}"] = float(np.trapezoid(cur - ora, FR)); row[f"rho_{name}"] = float(spearmanr(sc[m], err[m])[0])
            row[f"cov_{name}"] = float(m.sum() / m_ok.sum())
            # same-points AUSE for fair comparison against the baselines
            if name in matches:
                for bname in ("neg_conf", "mv_depth"):
                    mb = m & np.isfinite(scores[bname])
                    c2, o2 = sparsification(scores[bname][mb], err[mb])
                    row[f"ause_{bname}@{name}"] = float(np.trapezoid(c2 - o2, FR))
                    c3, o3 = sparsification(sc[mb], err[mb])
                    row[f"ause_{name}@{name}"] = float(np.trapezoid(c3 - o3, FR))
        rows.append(row)
    json.dump(rows, open(a.out, "w"))
    names = ["neg_conf", "mv_depth"] + list(matches) + [f"refit_{n}" for n in refit]
    from p2_auroc import auroc
    S = sorted({r["s"] for r in rows})
    for cls in ("scene", "print"):
        R = [r for r in rows if r["cls"] == cls]
        print(f"\n== {cls} (n={len(R)}): AUSE (lower better) / Spearman rho with depth error; [same points as the matcher]")
        for nm in names:
            au = np.nanmean([r.get(f"ause_{nm}", np.nan) for r in R]); rh = np.nanmean([r.get(f"rho_{nm}", np.nan) for r in R])
            extra = ""
            if nm in matches:
                extra = " | same pts: self {:.4f} conf {:.4f} mv {:.4f} cov {:.2f}".format(
                    *[np.nanmean([r.get(k, np.nan) for r in R]) for k in (f"ause_{nm}@{nm}", f"ause_neg_conf@{nm}", f"ause_mv_depth@{nm}", f"cov_{nm}")])
            print(f"  {nm:9s} AUSE {au:.4f} rho {rh:+.3f}{extra}")
    print("\nprint detector (sequence mean score), AUROC print vs scene by s:")
    print("  score     " + " ".join(f"{s:<6}" for s in S))
    for nm in names:
        vals = []
        for s in S:
            P = [r.get(f"mean_{nm}", np.nan) for r in rows if r["s"] == s and r["cls"] == "print"]
            N = [r.get(f"mean_{nm}", np.nan) for r in rows if r["s"] == s and r["cls"] == "scene"]
            vals.append(auroc(P, N))
        print(f"  {nm:9s} " + " ".join(f"{v:.3f} " for v in vals))


if __name__ == "__main__":
    main()
