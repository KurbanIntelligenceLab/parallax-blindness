"""S7b: real-gyroscope rotations for the ETH3D OOD twins (gyro-aided RBA-select with measured gyro error).

ETH3D SLAM ships four IMUs per recording (imu.txt .. imu4.txt: timestamp, angular velocity rad/s, acceleration), on
the camera clock, ~210 Hz, without camera-IMU extrinsics. We use imu.txt only (one gyro, as on a phone).
Calibration uses GT poses only (groundtruth.txt; never a twin decision):
  per recording, intervals of ~0.05 s of GT (one frame step for the sfm_* recordings, whose GT is at frame rate) give the camera rotation increment dC = R_wc(t0)^T R_wc(t1) and
  the integrated gyro increment; log dC = R_cb (int w dt - b dt), so the camera-IMU rotation R_cb (Kabsch), the bias b
  (median rate residual) and an IMU time offset (grid +-40 ms) are fitted alternately.
A twin from recording r uses R_cb and the time offset of the OTHER recordings (chordal mean / median: one rig), and a
bias from recording r's own intervals that end at least 2 s away from the twin's frames (a stand-in for an online bias
estimate; no data of the twin's time window enters it). Bias 'none' is reported too.
Gyro relative rotation frame 0 -> k (x_k = R x_0, meta.json convention): R = R_cb D^T R_cb^T with
D = prod exp([(w - b) dt]x) over [t_0, t_k] (camera timestamps + offset). s = 0 twins are synthetic rotations of one
frame (no real interval); they get the real gyro error of their source frame's next k frames, E_k = R_gyro R_gt^T, applied
to the synthetic rotation (so the control sees real gyro error).
Output JSON: per twin key, gyro rotations (bias lwo and none) and per-frame error vs the meta GT and vs GT interpolated at
the image times; plus calibration per recording and error summaries (per-axis sigma).
Usage: gyro_eth.py --seq_list LIST --imu_root DIR --traj_root DIR --out OUT.json"""
import argparse, json, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

WIN_S, OFFSETS = 2.0, np.arange(-0.040, 0.0401, 0.002)


def load_imu(path):
    a = np.loadtxt(path, comments="#")
    return a[:, 0], a[:, 1:4]


def load_gt(path):
    a = np.loadtxt(path, comments="#")
    return a[:, 0], Rot.from_quat(a[:, 4:8])                              # camera-to-world, scalar-last


def integ_lin(t, w, ta, tb):
    """First-order integral of w over [ta, tb] (trapezoid with linear interpolation at the ends), vectorised over ta/tb."""
    cw = np.r_[np.zeros((1, 3)), np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(t)[:, None], 0)]
    F = lambda x: np.stack([np.interp(x, t, cw[:, j]) for j in range(3)], -1)
    return F(tb) - F(ta)


def integ_rot(t, w, ta, tb, b):
    """D = prod exp([(w - b) dt]x) over [ta, tb], samples linearly interpolated at the ends; tb < ta (a twin frame
    recorded before frame 0) gives the inverse of the forward product."""
    if tb < ta:
        return integ_rot(t, w, tb, ta, b).inv()
    inner = (t > ta) & (t < tb)
    ts = np.r_[ta, t[inner], tb]
    ws = np.stack([np.interp(ts, t, w[:, j]) for j in range(3)], -1) - b
    D = Rot.identity()
    for i in range(len(ts) - 1):
        D = D * Rot.from_rotvec(0.5 * (ws[i] + ws[i + 1]) * (ts[i + 1] - ts[i]))
    return D


def kabsch(A, B):
    """R minimising sum |B_i - R A_i|^2."""
    U, _, Vt = np.linalg.svd(B.T @ A)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def calib_intervals(gt_t, gt_R, imu_t, imu_w, off):
    """Intervals of ~0.05 s of GT samples (at least one step) inside the IMU span: centres, dt, camera rotvec from GT, first-order gyro integral."""
    md = float(np.median(np.diff(gt_t))); gap = max(1, int(round(0.05 / md)))     # ~0.05 s (sfm_* GT is at frame rate)
    i0 = np.arange(0, len(gt_t) - gap, gap); i1 = i0 + gap
    ok = (gt_t[i0] + off > imu_t[0]) & (gt_t[i1] + off < imu_t[-1]) & (gt_t[i1] - gt_t[i0] < 2.5 * gap * md)
    i0, i1 = i0[ok], i1[ok]
    vc = (gt_R[i0].inv() * gt_R[i1]).as_rotvec()
    vb = integ_lin(imu_t, imu_w, gt_t[i0] + off, gt_t[i1] + off)
    return 0.5 * (gt_t[i0] + gt_t[i1]), gt_t[i1] - gt_t[i0], vc, vb, gt_t[i0], gt_t[i1]


def fit_calib(vc, vb, dt, iters=4):
    b = np.zeros(3)
    for _ in range(iters):
        R = kabsch(vb - b * dt[:, None], vc)
        b = np.median((vb - vc @ R) / dt[:, None], 0)                    # R^T vc as rows: vc @ R
    res = np.linalg.norm(vc - (vb - b * dt[:, None]) @ R.T, axis=1) / dt
    return R, b, float(np.median(res))


def calibrate(gt_t, gt_R, imu_t, imu_w):
    best = None
    for off in OFFSETS:
        _, dt, vc, vb, _, _ = calib_intervals(gt_t, gt_R, imu_t, imu_w, off)
        R, b, r = fit_calib(vc, vb, dt)
        if best is None or r < best[3]:
            best = (off, R, b, r)
    return best


def chordal_mean(Rs):
    U, _, Vt = np.linalg.svd(np.sum(Rs, 0))
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--imu_root", required=True)
    ap.add_argument("--traj_root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seqs = [l.strip() for l in open(a.seq_list) if l.strip() and "/eth-" in l]
    metas = {sd: json.load(open(os.path.join(sd, "meta.json"))) for sd in seqs}
    recs = sorted({m["src_scene"] for m in metas.values()})
    cams, src, data, cal = {}, {}, {}, {}
    for r in recs:
        cj = json.load(open(os.path.join(a.traj_root, r, "cams.json")))
        cams[r] = {int(k): v for k, v in cj["frames"].items()}; src[r] = os.path.basename(cj["source"].rstrip("/"))
        imu_t, imu_w = load_imu(os.path.join(a.imu_root, src[r], "imu.txt"))
        gt_t, gt_R = load_gt(os.path.join(cj["source"], "groundtruth.txt"))
        data[r] = (imu_t, imu_w, gt_t, gt_R)
        off, R, b, res = calibrate(gt_t, gt_R, imu_t, imu_w)
        cal[r] = {"offset_s": float(off), "R_cb": R.tolist(), "bias": b.tolist(), "res_rad_s": res}
        print(f"  {r}: offset {off * 1e3:+.0f} ms, bias {np.round(b, 4).tolist()} rad/s, residual {res:.4f} rad/s", flush=True)
    out = {"calib": cal, "twins": {}}
    for r in recs:                                                       # leave-one-recording-out rig calibration
        others = [o for o in recs if o != r and np.isfinite(cal[o]["res_rad_s"])]
        Rl = chordal_mean(np.array([cal[o]["R_cb"] for o in others])); offl = float(np.median([cal[o]["offset_s"] for o in others]))
        dev = np.degrees(np.linalg.norm(Rot.from_matrix(Rl @ np.array(cal[r]["R_cb"]).T).as_rotvec()))
        cal[r].update(R_cb_loro=Rl.tolist(), offset_loro_s=offl, R_cb_own_vs_loro_deg=float(dev))
        imu_t, imu_w, gt_t, gt_R = data[r]
        cen, dt, vc, vb, ta, tb = calib_intervals(gt_t, gt_R, imu_t, imu_w, offl)
        rate = (vb - vc @ Rl) / dt[:, None]
        Rcb = Rot.from_matrix(Rl)
        slerp = Slerp(gt_t, gt_R)
        for sd, m in metas.items():
            if m["src_scene"] != r:
                continue
            fr = m["src_frames"]
            if m["s"] == 0:                                              # synthetic rotations of frame fr[0]: real error of the next frames
                f0 = fr[0]; nxt = [f0 + k for k in range(1, len(fr))]
                if not all(f in cams[r] for f in nxt):
                    nxt = [f0 - k for k in range(1, len(fr))]
                real = [f0] + nxt
            else:
                real = fr
            ts = [cams[r][f]["timestamp"] for f in real]
            lo, hi = min(ts) - WIN_S, max(ts) + WIN_S
            keep = (tb < lo) | (ta > hi)
            b = np.median(rate[keep], 0) if keep.sum() > 50 else np.median(rate, 0)
            Rgt_real = [np.asarray(cams[r][f]["R_cw"]) @ np.asarray(cams[r][real[0]]["R_cw"]).T for f in real[1:]]
            gt_meta = [np.asarray(c["R_cw"]) for c in m["cams"][1:]]
            ent = {"src": r, "s": m["s"], "cls": m["cls"], "bias_lwo": b.tolist(), "n_bias_intervals": int(keep.sum())}
            for name, bb in (("lwo", b), ("none", np.zeros(3))):
                Rg, err_meta, err_interp = [], [], []
                for k in range(1, len(real)):
                    D = integ_rot(imu_t, imu_w, ts[0] + offl, ts[k] + offl, bb)
                    Rk = (Rcb * D.inv() * Rcb.inv()).as_matrix()          # x_k = R x_0
                    Gi = (slerp([ts[k]])[0].inv() * slerp([ts[0]])[0]).as_matrix()   # GT at the image times, same convention
                    if m["s"] == 0:                                      # real gyro error carried onto the synthetic rotation
                        E = Rk @ Rgt_real[k - 1].T
                        Rk = E @ gt_meta[k - 1]
                        Ei = Rot.from_matrix(E).as_rotvec(); err_interp.append(Ei.tolist())
                    else:
                        err_interp.append(Rot.from_matrix(Rk @ Gi.T).as_rotvec().tolist())
                    Rg.append(Rk.tolist())
                    err_meta.append(Rot.from_matrix(np.asarray(Rk) @ gt_meta[k - 1].T).as_rotvec().tolist())
                ent[name] = {"R": Rg, "err_meta_rotvec": err_meta, "err_interp_rotvec": err_interp}
            key = sd.rstrip("/").replace("/", "__")[-180:]
            out["twins"][key] = ent
    summ = {}
    for name in ("lwo", "none"):
        for ref in ("err_meta_rotvec", "err_interp_rotvec"):
            E = np.degrees(np.array([e for t in out["twins"].values() if t["s"] > 0 and t["cls"] == "scene" for e in t[name][ref]]))
            ang = np.linalg.norm(E, axis=1)
            summ[f"{name}/{ref}"] = {"n": int(len(E)), "sigma_axis_rms_deg": float(np.sqrt(np.mean(E ** 2))),
                                     "angle_med_deg": float(np.median(ang)), "angle_p90_deg": float(np.percentile(ang, 90)),
                                     "angle_p95_deg": float(np.percentile(ang, 95)), "frac_axis_within_3sigma": None}
            s_ = summ[f"{name}/{ref}"]["sigma_axis_rms_deg"]; summ[f"{name}/{ref}"]["frac_axis_within_3sigma"] = float(np.mean(np.abs(E) <= 3 * s_))
    out["summary"] = summ
    out["R_cb_own_vs_loro_deg"] = {r: cal[r]["R_cb_own_vs_loro_deg"] for r in recs}
    json.dump(out, open(a.out, "w"))
    for k, v in summ.items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()}, flush=True)
    dv = np.array(list(out["R_cb_own_vs_loro_deg"].values()))
    print(f"R_cb own vs leave-one-out: median {np.median(dv):.3f} deg, max {dv.max():.3f} deg; offsets ms "
          f"{np.round([cal[r]['offset_s'] * 1e3 for r in recs]).tolist()}", flush=True)


if __name__ == "__main__":
    main()
