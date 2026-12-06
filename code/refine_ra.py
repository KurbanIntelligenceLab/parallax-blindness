"""Measure-or-guess arbitration (RA): training-free, test-time correction of a 3D foundation model's frame-0
depth by the parallax the images show, with cameras and depth refined jointly and an observability test.

Per sequence (frames 0..V-1, model outputs from run_models.py):
  1. Dense flow 0 -> k (RAFT, forward-backward checked) and a textured correspondence subsample.
  2. Observability test per frame: the best pure rotation with a free focal (K_f R K_f^-1) explains the
     correspondences to residual e_rot. A pure rotation carries no depth information.
  3. Multi-start joint refinement. Starts: the model depth, its best-fit plane ("print" hypothesis) and its
     relief flipped about that plane ("hollow" hypothesis). For each start, alternate
       cameras  <- PnP (RANSAC, then LM on inliers) of the current depth against the flow correspondences
       depth    <- plane-sweep MAP (refine_mc.refine_frame0_sweep): prior = the model depth (confidence-weighted),
                   evidence = flow residual under the current cameras, aggregated over a window.
     and score the start by its final median reprojection error (px) over all frames.
  4. Output: the best start's depth, unless no frame beats its pure-rotation fit by a margin (then the model
     depth, bit-identical: "guess" is the right answer when parallax cannot decide).
"""
import argparse, json, os, time
import numpy as np
import torch
import cv2
from refine_mc import Flow, load_frames, refine_frame0_sweep, quat_to_R, pose_error


def textured_sample(img, ok, step=4, grad_thr=4.0):
    """Grid subsample of flow-valid pixels with enough image gradient (no grey/untextured regions)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gm = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 4.0
    m = ok & (gm > grad_thr)
    ys, xs = np.mgrid[step // 2:img.shape[0]:step, step // 2:img.shape[1]:step]
    keep = m[ys, xs]
    return np.stack([xs[keep], ys[keep]], 1).astype(np.float64)


def rotation_free_focal(p0, p1, f0, c, scales=np.linspace(0.8, 1.25, 10)):
    """Best pure-rotation fit with a free focal; returns the median px residual and the focal."""
    best = (np.inf, f0)
    for sc in scales:
        f = f0 * sc
        cx, cy = (c, c) if np.isscalar(c) else (float(c[0]), float(c[1]))     # principal point; scalar for square frames
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        Ki = np.linalg.inv(K)
        r0 = (Ki @ np.c_[p0, np.ones(len(p0))].T).T; r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
        r1 = (Ki @ np.c_[p1, np.ones(len(p1))].T).T; r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
        U, _, Vt = np.linalg.svd(r1.T @ r0)
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        q = (K @ (R @ r0.T)).T; q = q[:, :2] / q[:, 2:3]
        e = float(np.median(np.linalg.norm(q - p1, axis=1)))
        if e < best[0]:
            best = (e, f)
    return best


def backproject(D, pts, K):
    z = D[pts[:, 1].astype(int), pts[:, 0].astype(int)].astype(np.float64)
    return np.stack([(pts[:, 0] - K[0, 2]) / K[0, 0] * z, (pts[:, 1] - K[1, 2]) / K[1, 1] * z, z], 1)


def pnp(D, p0, p1, K, n_max=3000):
    """Camera of frame k from the frame-0 depth hypothesis D and the correspondences p0 -> p1."""
    if len(p0) > n_max:
        sel = np.random.default_rng(0).choice(len(p0), n_max, replace=False)
        p0, p1 = p0[sel], p1[sel]
    X = backproject(D, p0, K)
    ok = np.isfinite(X).all(1) & (X[:, 2] > 0)
    X, q = X[ok], p1[ok]
    if len(X) < 30:
        return None, None, np.inf
    good, rv, tv, inl = cv2.solvePnPRansac(X, q, K, None, iterationsCount=200, reprojectionError=2.0,
                                           flags=cv2.SOLVEPNP_EPNP)
    if not good or inl is None or len(inl) < 20:
        return None, None, np.inf
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[inl], q[inl], K, None, rv, tv)
    R, _ = cv2.Rodrigues(rv)
    proj, _ = cv2.projectPoints(X, rv, tv, K, None)
    e = float(np.median(np.linalg.norm(proj[:, 0] - q, axis=1)))
    return R, tv.ravel(), e


def plane_through(D, K, stride=8):
    """Least-squares plane through the model's frame-0 points, as a depth map (the 'print' hypothesis)."""
    h, w = D.shape
    ys, xs = np.mgrid[int(0.1 * h):int(0.9 * h):stride, int(0.1 * w):int(0.9 * w):stride]
    X = backproject(D, np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64), K)
    c = X.mean(0)
    _, _, Vt = np.linalg.svd(X - c, full_matrices=False)
    n = Vt[-1] if Vt[-1][2] > 0 else -Vt[-1]
    d = float(n @ c)
    yy, xx = np.mgrid[0:h, 0:w]
    ray = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx, dtype=np.float64)], -1)
    den = ray @ n
    Dp = np.where(den > 1e-6, d / np.maximum(den, 1e-6), np.nan)
    Dp = np.where(np.isfinite(Dp) & (Dp > 0), Dp, np.nanmedian(D))
    return Dp.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--in_root", required=True); ap.add_argument("--model", default="vggt")
    ap.add_argument("--out_root", required=True); ap.add_argument("--out_model", default=None)
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--sigma0", type=float, default=0.3); ap.add_argument("--c_ref", type=float, required=True)
    ap.add_argument("--gamma", type=float, default=1.0); ap.add_argument("--sigma_f", type=float, default=1.0)
    ap.add_argument("--rho_max", type=float, default=9.0); ap.add_argument("--n_bins", type=int, default=192)
    ap.add_argument("--win", type=int, default=15)
    ap.add_argument("--sweep_near", type=float, default=4.0); ap.add_argument("--sweep_far", type=float, default=4.0)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--rot_margin_px", type=float, default=0.3,
                    help="a frame carries depth evidence only if the joint fit beats its free-focal rotation fit by this")
    ap.add_argument("--rot_abs_px", type=float, default=0.8, help="rotation fits below this residual (px) = no evidence")
    ap.add_argument("--starts", default="model,plane,flip")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true"); ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--save_debug", action="store_true")
    a = ap.parse_args()
    a.span = 1.5; a.mode = "sweep"
    device = "cuda"
    out_dir = os.path.join(a.out_root, a.out_model or f"{a.model}_ra"); os.makedirs(out_dir, exist_ok=True)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][a.shard::a.n_shards]
    flow = Flow(device)
    print(f"[refine_ra] n_seq={len(seqs)} gpu={torch.cuda.get_device_name(0)} args={vars(a)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        src = os.path.join(a.in_root, a.model, key + ".npz"); of = os.path.join(out_dir, key + ".npz")
        if (a.skip_existing and os.path.exists(of)) or not os.path.exists(src):
            continue
        z = dict(np.load(src, allow_pickle=True)); ims = load_frames(sd, a.res)
        D0 = z["depth_z"][0].astype(np.float32); conf0 = z["conf"][0].astype(np.float32)
        f0 = float(z["focal_px"][0]) * a.res / float(z["res"]); c = (a.res - 1) / 2
        K = np.array([[f0, 0, c], [0, f0, c], [0, 0, 1.0]])
        t0 = time.time()
        flows, corr, rot = [], [], []
        for k in range(1, len(ims)):
            fl, ok = flow(ims[0], ims[k])
            fl_np, ok_np = fl.cpu().numpy(), ok.cpu().numpy()
            p0 = textured_sample(ims[0], ok_np)
            p1 = p0 + fl_np[p0[:, 1].astype(int), p0[:, 0].astype(int)].astype(np.float64)
            flows.append((fl, ok)); corr.append((p0, p1))
            rot.append(rotation_free_focal(p0, p1, f0, c) if len(p0) >= 30 else (0.0, f0))
        starts = {"model": D0, "plane": plane_through(D0, K)}
        flip = 1.0 / np.clip(2.0 / starts["plane"] - 1.0 / D0, 1e-6, None)
        starts["flip"] = np.clip(flip, 0.25 * float(D0.min()), 4.0 * float(D0.max())).astype(np.float32)
        a_eff = argparse.Namespace(**vars(a))
        results = {}
        for name in a.starts.split(","):
            D = starts[name]
            for it in range(a.iters):
                poses, errs = [], []
                for k, (p0, p1) in enumerate(corr):
                    R, t, e = pnp(D, p0, p1, K) if len(p0) >= 30 else (None, None, np.inf)
                    poses.append((R, t)); errs.append(e)
                D, dlog, n_ev = refine_frame0_sweep(D0, conf0, flows, [(R, t if t is not None else np.zeros(3)) if R is not None else (None, None) for R, t in poses], K, a_eff, device)
            # final camera fit to the final depth and the score
            poses, errs = [], []
            for p0, p1 in corr:
                R, t, e = pnp(D, p0, p1, K) if len(p0) >= 30 else (None, None, np.inf)
                poses.append((R, t)); errs.append(e)
            results[name] = (float(np.nanmedian(errs)), D, poses, errs)
        best = min(results, key=lambda n: results[n][0])
        score, Dbest, poses, errs = results[best]
        # observability: frames whose free-focal rotation fit is (about) as good as the joint fit carry no depth evidence
        evid = [np.isfinite(e) and (er > a.rot_abs_px) and (er > e + a.rot_margin_px) for (er, _), e in zip(rot, errs)]
        if any(evid):
            if not all(evid):   # redo the depth with only the evidence-bearing frames
                pz = [(R, t) if ev and R is not None else (None, None) for (R, t), ev in zip(poses, evid)]
                Dbest, _, _ = refine_frame0_sweep(D0, conf0, flows, pz, K, a_eff, device)
            Dout, flag = Dbest, 1
        else:
            Dout, flag = D0, 0
        z["depth_z"] = z["depth_z"].copy(); z["depth_z"][0] = Dout
        z["ra_flag"] = np.int8(flag); z["ra_start"] = best
        z["ra_info"] = np.array([[k + 1, rot[k][0], rot[k][1] / f0, errs[k], float(evid[k])] for k in range(len(errs))], dtype=np.float32)
        z["ra_scores"] = np.array([results[n][0] for n in a.starts.split(",")], dtype=np.float32)
        z["ra_runtime_s"] = np.float32(time.time() - t0)
        mp = os.path.join(sd, "meta.json")
        if os.path.exists(mp):
            import ast
            m = json.load(open(mp))
            if "cams" in m:
                cams = m["cams"] if isinstance(m["cams"], list) else ast.literal_eval(m["cams"])
                pe = [(k + 1,) + pose_error(R, t, np.array(cams[k + 1]["R_cw"]), np.array(cams[k + 1]["t_cw"]))
                      for k, (R, t) in enumerate(poses) if R is not None]
                if pe:
                    z["ra_pose_err"] = np.array(pe, dtype=np.float32)
        np.savez_compressed(of, **z)
        if i % a.log_every == 0:
            print(f"  {i}/{len(seqs)} {key[-55:]} start={best} flag={flag} scores={np.round(z['ra_scores'], 2).tolist()} "
                  f"rot_err={[round(r[0], 2) for r in rot]} fit_err={[round(e, 2) for e in errs]} {time.time() - t0:.1f}s", flush=True)
    print("[refine_ra] done", flush=True)


if __name__ == "__main__":
    main()
