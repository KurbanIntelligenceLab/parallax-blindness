"""P2 step 2: RBA's plane-vs-relief model selection driven by VGGT's own attention correspondences instead of RAFT.

Same machinery as refine_ba.py --decision select (imported, unchanged): the relief family around the model's layout
plane, lam = 1 (model relief) vs lam = 0 (plane) vs lam = -1, each with its own cameras, slant and focal scale,
Huber 1 px, priors lam ~ N(1, 0.5^2), fs ~ N(1, 0.1^2); LR_h = 2 (cost_1 - cost_h) / sigma^2 with sigma the robust
residual scale of the best hypothesis. Only the correspondences change:
  --src attn : p2_attn_corr.py readout (frame-0 patch centres -> sub-patch position), kept where the 3x3 window mass
               >= --min_mass and the forward-backward check <= --max_bwd patches
  --src raft : p2_raft_ref.py RAFT flow at the same patch centres (forward-backward consistent points)
  --src track: VGGT's own tracking head at the same points (p2_track.py; vis >= --track_vis, conf quantile --mass_q)
  --src gt   : GT correspondences at the same points (upper bound of what any matcher can give)
The model depth / cameras / focal come from the p2_attn_corr.py npz (the same forward pass).
Output: one JSON line per sequence with lam_free, costs, sigma, LR0, LR-1, n points per frame, pose errors of the
lam 1 / lam 0 fits and of the model, runtime.
"""
import argparse, json, os, time
import numpy as np
import cv2
from refine_ba import frame0_grid, solve, unpack, data_cost
from refine_mc import quat_to_R, pose_error
from p2_common import patch_centres, bilinear, gt_corr, seq_info


def corr_for(src, z, zr, sd, a, P):
    xy0 = patch_centres(518)
    if src == "attn":
        pos = z["pos"].astype(np.float64)[a.readout_l, a.readout_m]            # [S-1, P, 2]
        mass = z["mass"].astype(np.float64)[a.readout_l, a.readout_m]; bwd = z["bwd"][a.readout_l, a.readout_m]
        ok = (mass >= a.min_mass) & (bwd <= a.max_bwd)
        if a.mass_q > 0:
            ok &= mass >= np.quantile(mass, a.mass_q, axis=1, keepdims=True)
    elif src == "track":
        zt = np.load(os.path.join(a.track_dir, os.path.basename(str(z["_file"]))))
        pos = zt["pos"].astype(np.float64); ok = zt["vis"] >= a.track_vis
        if a.mass_q > 0:
            ok &= zt["conf"] >= np.quantile(zt["conf"], a.mass_q, axis=1, keepdims=True)
    elif src == "raft":
        pos = zr["pos"].astype(np.float64); ok = zr["ok"].astype(bool)
    else:
        _, _, _, pos, ok = gt_corr(sd)
        ok = ok & np.all(np.isfinite(pos), -1)
    ok = ok & np.all(np.isfinite(pos), -1) & (pos[..., 0] >= 0) & (pos[..., 0] <= 517) & (pos[..., 1] >= 0) & (pos[..., 1] <= 517)
    return xy0, pos, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--attn_dir", required=True)
    ap.add_argument("--raft_dir", default=None); ap.add_argument("--src", choices=["attn", "raft", "gt", "track"], default="attn")
    ap.add_argument("--readout_l", type=int, default=0, help="index into the npz layer axis (sel mode: 0)")
    ap.add_argument("--readout_m", type=int, default=0, help="index into the npz head axis (sel mode: 0)")
    ap.add_argument("--min_mass", type=float, default=0.0); ap.add_argument("--max_bwd", type=float, default=99)
    ap.add_argument("--track_dir", default=None); ap.add_argument("--track_vis", type=float, default=0.5)
    ap.add_argument("--mass_q", type=float, default=0.0, help="keep points above this per-frame quantile of the window mass")
    ap.add_argument("--hyp_nfev", type=int, default=100)
    ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    pri = {"lam_sd": 0.5, "fs_sd": 0.1, "w": 1.0}
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["seq"] for l in open(a.out)}
    fo = open(a.out, "a")
    for i, sd in enumerate(seqs):
        if sd in done:
            continue
        key = sd.rstrip("/").replace("/", "__")[-180:]
        fz = os.path.join(a.attn_dir, key + ".npz")
        if not os.path.exists(fz):
            continue
        z = dict(np.load(fz, allow_pickle=True)); z["_file"] = fz
        zr = np.load(os.path.join(a.raft_dir, key + ".npz")) if a.src == "raft" else None
        t0 = time.time()
        D0, f0, c, U, V, rho0, pc = frame0_grid(z)
        xy0, pos, ok = corr_for(a.src, z, zr, sd, a, len(patch_centres(518)))
        u = (xy0[:, 0] - c[0]) / f0; v = (xy0[:, 1] - c[1]) / f0
        r0 = bilinear(rho0, xy0)
        data, nk = [], []
        for k in range(pos.shape[0]):
            m = ok[k] & np.isfinite(r0)
            nk.append(int(m.sum()))
            if m.sum() < 30:
                continue
            data.append((u[m], v[m], r0[m], pc[0] * u[m] + pc[1] * v[m] + pc[2], pos[k][m], f0, c))
        frames = [k for k in range(pos.shape[0]) if nk[k] >= 30]
        nf = len(data)
        rec = {"seq": sd, **seq_info(sd), "src": a.src, "n": nk}
        if nf == 0:
            rec["skip"] = 1; fo.write(json.dumps(rec) + "\n"); fo.flush(); continue
        Rm = [quat_to_R(qq) for qq in z["cam_quats"].astype(np.float64)]
        cam_model = []
        for k in frames:
            Rk = Rm[k + 1].T @ Rm[0]; tk = Rm[k + 1].T @ (z["cam_trans"][0] - z["cam_trans"][k + 1])
            cam_model.append(np.r_[cv2.Rodrigues(Rk)[0].ravel(), tk])
        best = None
        for lam0 in (1.0, 0.0, -1.0):
            try:
                r = solve(data, nf, np.r_[lam0, 0, 0, 0, np.concatenate(cam_model)], pri)
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
        hyp = {}
        for h in (1.0, 0.0, -1.0):
            fits = []
            for x0 in (np.r_[h, best.x[1:]], np.r_[h, 0, 0, 0, np.concatenate(cam_model)]):
                try:
                    fits.append(solve(data, nf, x0, pri, max_nfev=a.hyp_nfev, lam_fix=h).x)
                except Exception:
                    pass
            fits = fits or [np.r_[h, best.x[1:]]]
            costs = [data_cost(x, data, nf) for x in fits]
            j = int(np.argmin([cc[0] for cc in costs]))
            hyp[h] = (fits[j], costs[j][0], costs[j][1])
        rmin = min(hyp.values(), key=lambda t: t[1])[2]
        sig = max(1.4826 * float(np.median(np.abs(rmin))), 0.1)
        lr = {h: 2 * (hyp[1.0][1] - hyp[h][1]) / sig ** 2 for h in (0.0, -1.0)}
        # model-hypothesis residual with the model's OWN cameras (no refit): does VGGT's geometry agree with its attention?
        p_model = np.r_[1.0, 0, 0, 0, np.concatenate(cam_model)]
        c_model, r_model = data_cost(p_model, data, nf)
        rec.update({"lam_free": float(best.x[0]), "cost_free": float(data_cost(best.x, data, nf)[0]),
                    "cost1": hyp[1.0][1], "cost0": hyp[0.0][1], "costm1": hyp[-1.0][1], "sigma": sig,
                    "LR0": lr[0.0], "LRm1": lr[-1.0], "n_tot": int(len(rmin) // 2),
                    "cost_model_cams": c_model, "med_res_model_cams": float(np.median(np.abs(r_model))),
                    "med_res1": float(np.median(np.abs(hyp[1.0][2]))), "med_res0": float(np.median(np.abs(hyp[0.0][2])))})
        m = json.load(open(os.path.join(sd, "meta.json")))
        pe = {}
        for name, p in (("model", p_model), ("lam1", hyp[1.0][0]), ("lam0", hyp[0.0][0]), ("free", best.x)):
            cams = unpack(p, nf)[4]
            pe[name] = [pose_error(cv2.Rodrigues(cams[j, :3].reshape(3, 1))[0], cams[j, 3:],
                                   np.array(m["cams"][k + 1]["R_cw"]), np.array(m["cams"][k + 1]["t_cw"])) for j, k in enumerate(frames)]
        rec["pose_err"] = {k_: np.array(v, dtype=float).tolist() for k_, v in pe.items()}
        rec["frames"] = frames
        rec["hyp_params"] = {str(h): [float(hyp[h][0][0]), float(hyp[h][0][1]), float(hyp[h][0][2]), float(np.exp(hyp[h][0][3]))]
                             for h in (1.0, 0.0, -1.0)}
        rec["hyp_cams"] = {str(h): unpack(hyp[h][0], nf)[4].tolist() for h in (1.0, 0.0)}
        rec["t"] = time.time() - t0
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        if i % 20 == 0:
            print(f"  {i}/{len(seqs)} {rec['cls']} s={rec['s']} lam={rec['lam_free']:.2f} LR0={rec['LR0']:.1f} sig={sig:.2f} "
                  f"n={nk} {rec['t']:.1f}s", flush=True)
    print("[p2_rba_attn] done", flush=True)


if __name__ == "__main__":
    main()
