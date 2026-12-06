"""Baseline: bundle adjustment with a soft monocular-depth prior (MegaSaM / MP-SfM style) on the same RAFT evidence.

Per sequence, frame-0 points that are textured and flow-valid in every frame get a free inverse depth each, the
cameras (6-DoF per frame) and a shared focal scale are free, and a prior pulls each log inverse depth to the model's,
with weight w. The weight is lowered step by step (warm starts: w = 100 -> 0), so one run traces the whole family
from "trust the model" to "pure triangulation". Output per w: the relief of the refined frame-0 points (plane
residual of normalised inverse depth over points in the central 80% box), next to the model's relief at the same
points, so that the evaluation can scale the dense harness score q by relief_w / relief_model. JSONL, one line per
sequence; the decision rules and the threshold choice live in prior_ba_eval.py."""
import argparse, json, os, time
import numpy as np
import torch
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from refine_mc import Flow, load_frames, quat_to_R
from refine_ra import textured_sample
from refine_ba import frame0_grid

WS = (100.0, 10.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.0)


def relief_pts(rho, x, y, box):
    d = rho[box] / rho[box].mean()
    A = np.c_[x[box], y[box], np.ones(box.sum())]
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    return float(np.std(d - A @ coef))


def residuals(p, u, v, qs, oks, f0, c, nf, n, lr0, w, sp):
    lr, lfs, cams = p[:n], p[n], p[n + 1:].reshape(nf, 6)
    f = f0 * np.exp(lfs)
    uu, vv = u * f0 / f, v * f0 / f
    rho = np.maximum(np.exp(lr), 1e-8)
    X = np.stack([uu / rho, vv / rho, 1 / rho], 1)
    out = []
    for k in range(nf):
        R, _ = cv2.Rodrigues(cams[k, :3].reshape(3, 1))
        Xk = X @ R.T + cams[k, 3:]
        zk = np.maximum(Xk[:, 2], 1e-6)
        out.append(np.where(oks[k], f * Xk[:, 0] / zk + c[0] - qs[k][:, 0], 0.0))
        out.append(np.where(oks[k], f * Xk[:, 1] / zk + c[1] - qs[k][:, 1], 0.0))
    out.append(w * (lr - lr0) / sp)
    out.append(np.array([lfs / 0.1]))
    return np.concatenate(out)


def sparsity(nf, n):
    S = lil_matrix((2 * nf * n + n + 1, n + 1 + 6 * nf), dtype=int)
    idx = np.arange(n)
    for k in range(nf):
        for half in range(2):
            rows = (2 * k + half) * n + idx
            S[rows, idx] = 1; S[rows, n] = 1
            for j in range(6):
                S[rows, n + 1 + 6 * k + j] = 1
    S[2 * nf * n + idx, idx] = 1
    S[2 * nf * n + n, n] = 1
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--in_root", required=True)
    ap.add_argument("--model", default="vggt"); ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=518); ap.add_argument("--n_pts", type=int, default=800)
    ap.add_argument("--sigma_p", type=float, default=0.1, help="prior scale on log inverse depth")
    ap.add_argument("--max_nfev", type=int, default=60)
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    a = ap.parse_args()
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][a.shard::a.n_shards]
    out_path = f"{a.out}.shard{a.shard:03d}.jsonl"
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["seq_dir"] for l in open(out_path)}
    flow = Flow("cuda"); rng = np.random.default_rng(0)
    fo = open(out_path, "a")
    print(f"[prior_ba] n_seq={len(seqs)} done={len(done)} gpu={torch.cuda.get_device_name(0)}", flush=True)
    for i, sd in enumerate(seqs):
        if sd in done:
            continue
        key = sd.rstrip("/").replace("/", "__")[-180:]
        src = os.path.join(a.in_root, a.model, key + ".npz")
        if not os.path.exists(src):
            continue
        t0 = time.time()
        z = np.load(src, allow_pickle=True)
        D0, f0, c, U, V, rho0, pc = frame0_grid(z)
        ih, iw = D0.shape
        ims = load_frames(sd, a.res, hw=(ih, iw))
        nf = len(ims) - 1
        rec = {"seq_dir": sd, "n": 0}
        if nf >= 1:
            fl, ok_all = [], np.ones((ih, iw), bool)
            for k in range(1, nf + 1):
                f_, ok = flow(ims[0], ims[k]); f_, ok = f_.cpu().numpy(), ok.cpu().numpy()
                fl.append(f_); ok_all &= ok
            p0 = textured_sample(ims[0], ok_all)
            if len(p0) > a.n_pts:
                p0 = p0[rng.choice(len(p0), a.n_pts, replace=False)]
            n = len(p0)
            if n >= 50:
                xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
                u, v = U[yi, xi], V[yi, xi]
                qs = [p0 + fl[k][yi, xi].astype(np.float64) for k in range(nf)]
                oks = [np.ones(n, bool) for _ in range(nf)]
                lr0 = np.log(rho0[yi, xi])
                box = (xi >= 0.1 * iw) & (xi < 0.9 * iw) & (yi >= 0.1 * ih) & (yi < 0.9 * ih)
                Rm = [quat_to_R(qq) for qq in z["cam_quats"].astype(np.float64)]
                cams = []
                for k in range(1, nf + 1):
                    Rk = Rm[k].T @ Rm[0]; tk = Rm[k].T @ (z["cam_trans"][0] - z["cam_trans"][k])
                    cams.append(np.r_[cv2.Rodrigues(Rk)[0].ravel(), tk])
                x = np.r_[lr0, 0.0, np.concatenate(cams)]
                S = sparsity(nf, n)
                lo = np.r_[lr0 - 4.0, np.log(0.8), -np.inf * np.ones(6 * nf)]   # depth within e^4 of the model's
                hi = np.r_[lr0 + 4.0, np.log(1.25), np.inf * np.ones(6 * nf)]
                rec.update(n=n, relief_model=relief_pts(np.exp(lr0), p0[:, 0], p0[:, 1], box), relief={}, err={})
                for w in WS:
                    try:
                        x = np.clip(x, lo + 1e-9, hi - 1e-9)
                        r = least_squares(residuals, x, args=(u, v, qs, oks, f0, c, nf, n, lr0, w, a.sigma_p), bounds=(lo, hi),
                                          jac_sparsity=S, method="trf", tr_solver="lsmr", loss="huber", f_scale=1.0,
                                          x_scale="jac", max_nfev=a.max_nfev)
                        x = r.x
                        res = residuals(x, u, v, qs, oks, f0, c, nf, n, lr0, 0.0, a.sigma_p)[:2 * nf * n].reshape(nf, 2, n)
                        rec["relief"][str(w)] = relief_pts(np.exp(x[:n]), p0[:, 0], p0[:, 1], box)
                        rec["err"][str(w)] = float(np.median(np.hypot(res[:, 0], res[:, 1])))
                    except Exception as e:
                        rec["relief"][str(w)] = None
        rec["runtime_s"] = round(time.time() - t0, 2)
        fo.write(json.dumps(rec) + "\n"); fo.flush()
        if i % 100 == 0:
            print(f"  {i}/{len(seqs)} n={rec['n']} relief model {rec.get('relief_model')} -> {rec.get('relief', {}).get('0.0')} {rec['runtime_s']}s", flush=True)
    print("[prior_ba] done", flush=True)


if __name__ == "__main__":
    main()
