"""Unit tests for rba_fullseq.py (numpy/cv2/scipy/torch on CPU, no GPU, no RAFT; run: python test_rba_fullseq.py).

Synthetic decision-free npz: a 96 x 128 (non-square) model depth with relief, the saved flat fit (slant da, db, focal
scale fs) in rba_hyp_params row 1, cameras x_k = R_k x_0 + t_k, random-texture frames on disk, and an exact "flow" (the
plane seen from the true cameras) in place of RAFT.
1. Rotations: R_to_quat inverts quat_to_R; rel_to_c2w inverts model_rel_cams and keeps frame 0's pose bit for bit.
2. Plane: plane_depth with the identity camera equals flat_frame0 (rba_apply's frame 0) to 1e-5; a pixel of frame k back-
   projected with its plane depth lies on n . X = 1 in frame-0 coordinates.
3. Camera fit with the plane fixed: from a camera 2 deg / 30 % off, fit_camera recovers the true camera exactly from
   noise-free correspondences (1e-8) and, with 0.1 px noise, to the noise level (0.1 deg, 3 % of |t|; its robust cost is
   not above the truth's, i.e. the remaining error is the estimate's, not the optimiser's). With a useless model start
   (60 deg off, reversed translation) and 20 % gross outliers, camera_starts (EPnP, homography decompositions) still lead
   fit_camera to the true camera.
4. full_sequence end to end (exact flow): frame 0 bit-identical to flat_frame0, cameras = truth, frames k = the true plane
   depth (1e-4), cam2world / focal fields consistent, output cost ~ 0. The joint re-fit diagnostic (refine_ba.solve with its
   priors) returns the saved slant / focal when fs = 1 (the focal prior has no pull there); with fs = 1.07 the prior pulls
   its focal towards 1 (expected: the saved fits of refine_ba already carry that pull), its cost stays ~ 0.
5. regress mode: rba_apply.py itself (captured) and decide agree on 40 random decision-free files (switches, gate closed,
   LR orderings, NaN regions, a region below 100 points, a single-frame file): no mismatch, same switch count.
"""
import json, os, tempfile
import numpy as np
import cv2
import torch
import refine_ba as rb
import rba_fullseq as fsq

H, W, F0P = 96, 128, 110.0          # depth grid; model focal in grid pixels (res_hw = grid, so focal_px = F0P)


def rand_rot(rng, deg):
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    return cv2.Rodrigues((np.radians(deg) * ax).reshape(3, 1))[0]


def synth_z(rng, seq_dir=None, nf=3, da=0.03, db=-0.02, fs=1.07):
    yy, xx = np.mgrid[0:H, 0:W]
    D0 = 2.0 + 0.3 * np.sin(xx / 15.0) * np.cos(yy / 11.0) + 0.004 * xx          # model depth with relief
    Rc = [np.eye(3)] + [rand_rot(rng, 3.0) for _ in range(nf)]
    tc = [np.zeros(3)] + [rng.normal(size=3) * 0.1 for _ in range(nf)]
    z = {"depth_z": np.stack([D0] * (nf + 1)).astype(np.float32), "conf": np.ones((nf + 1, H, W), np.float32),
         "cam_quats": np.stack([fsq.R_to_quat(R) for R in Rc]).astype(np.float32), "cam_trans": np.stack(tc).astype(np.float32),
         "focal_px": np.full(nf + 1, F0P), "res": np.int64(W), "res_hw": np.array([H, W]),
         "rba_hyp": np.array([1.0, 50.0, 2.0, 60.0, 0.3, 9e3, -1e3, 2 * 1500 * nf], np.float32),
         "rba_hyp_params": np.array([[1, 0, 0, 1], [0, da, db, fs], [-1, 0, 0, 1]], np.float32),
         "rba_regions": np.c_[np.full(9, 0.05), np.full(9, 200)].astype(np.float32), "rba_gate": np.int8(1),
         "rba_decision": np.float32(1.0), "ra_flag": np.int8(3)}
    if seq_dir is not None:
        z["seq_dir"] = np.array(seq_dir)
    return z


def test_rotations():
    rng = np.random.default_rng(0)
    for _ in range(200):
        R = rand_rot(rng, rng.uniform(0, 179))
        assert np.allclose(fsq.quat_to_R(fsq.R_to_quat(R)), R, atol=1e-12)
    z = synth_z(rng)
    rel = fsq.model_rel_cams({k: z[k].astype(np.float64) if k in ("cam_quats", "cam_trans") else z[k] for k in z})
    cq, ct = fsq.rel_to_c2w(z, rel)
    assert np.array_equal(cq[0], z["cam_quats"][0].astype(np.float64)) and np.array_equal(ct[0], z["cam_trans"][0].astype(np.float64))
    rel2 = fsq.model_rel_cams({"cam_quats": cq, "cam_trans": ct})
    for (Ra, ta), (Rb, tb) in zip(rel, rel2):
        assert np.allclose(Ra, Rb, atol=1e-10) and np.allclose(ta, tb, atol=1e-10)
    print("1 rotations / pose composition: PASS")


def test_plane():
    rng = np.random.default_rng(1)
    z = synth_z(rng)
    P = fsq.plane_of(z)
    D_flat = fsq.flat_frame0(z)
    D_id, miss, d = fsq.plane_depth(P["n"], np.eye(3), np.zeros(3), P["f"], P["c"], P["hw"])
    assert miss == 0 and d == 1.0
    assert np.max(np.abs(D_id / D_flat - 1)) < 1e-5, np.max(np.abs(D_id / D_flat - 1))
    for _ in range(20):
        R, t = rand_rot(rng, 5.0), rng.normal(size=3) * 0.1
        Dk, miss, d = fsq.plane_depth(P["n"], R, t, P["f"], P["c"], P["hw"])
        assert d > 0 and miss == 0
        y, x = rng.integers(0, H), rng.integers(0, W)
        Xk = Dk[y, x] * np.array([(x - P["c"][0]) / P["f"], (y - P["c"][1]) / P["f"], 1.0])
        X0 = R.T @ (Xk - t)
        assert abs(P["n"] @ X0 - 1) < 1e-5, P["n"] @ X0
    print("2 plane depth: PASS")


def exact_corr(P, R, t, p0):
    """Frame-k pixels of the plane points at frame-0 pixels p0, for camera x_k = R x_0 + t."""
    uu, vv = (p0[:, 0] - P["c"][0]) / P["f"], (p0[:, 1] - P["c"][1]) / P["f"]
    rho = P["n"][0] * uu + P["n"][1] * vv + P["n"][2]
    X = np.stack([uu / rho, vv / rho, 1 / rho], 1) @ R.T + t
    return np.c_[P["f"] * X[:, 0] / X[:, 2] + P["c"][0], P["f"] * X[:, 1] / X[:, 2] + P["c"][1]]


def test_camera_fit():
    for noise, tol_r, tol_t in ((0.0, 1e-8, 1e-8), (0.1, 0.1, 0.03)):
        rng = np.random.default_rng(2)
        z = synth_z(rng)
        P = fsq.plane_of(z)
        p0 = np.floor(np.c_[rng.uniform(5, W - 6, 800), rng.uniform(5, H - 6, 800)])   # integer pixels, as textured_sample
        R, t = rand_rot(rng, 4.0), np.array([0.12, -0.05, 0.08])
        q = exact_corr(P, R, t, p0) + rng.normal(size=(len(p0), 2)) * noise
        dk = fsq.frame_data(P, p0, q)
        start = np.r_[cv2.Rodrigues(rand_rot(rng, 2.0) @ R)[0].ravel(), t * 1.3]
        cam, cost, med, nm = fsq.fit_camera(P, dk, dk, [("model", start)])
        Rf = cv2.Rodrigues(cam[:3].reshape(3, 1))[0]
        er, et = fsq.rot_angle(Rf, R), np.linalg.norm(cam[3:] - t) / np.linalg.norm(t)
        e_true = rb.residuals(np.r_[0.0, P["da"], P["db"], np.log(P["fs"]), cv2.Rodrigues(R)[0].ravel(), t], [dk], 1, fsq.PRI0)[:-2]
        c_true = 0.5 * float(np.sum(np.where(e_true ** 2 <= 1, e_true ** 2, 2 * np.abs(e_true) - 1)))
        assert er < tol_r and et < tol_t, (noise, er, et)
        assert cost <= c_true + 1e-9, (cost, c_true)
        print(f"3 camera fit (plane fixed), noise {noise} px: PASS (rot err {er:.2e} deg, |dt|/|t| {et:.2e}, med {med:.3f} px, "
              f"cost {cost:.4f} <= truth {c_true:.4f})")
    rng = np.random.default_rng(5)
    z = synth_z(rng); P = fsq.plane_of(z)
    p0 = np.floor(np.c_[rng.uniform(5, W - 6, 1000), rng.uniform(5, H - 6, 1000)])
    R, t = rand_rot(rng, 6.0), np.array([0.10, 0.04, -0.06])
    q = exact_corr(P, R, t, p0) + rng.normal(size=(len(p0), 2)) * 0.1
    bad = rng.random(len(p0)) < 0.2
    q[bad] += rng.uniform(-30, 30, size=(bad.sum(), 2))
    dk = fsq.frame_data(P, p0, q); dsub = fsq.frame_data(P, p0[:300], q[:300])
    e_true = rb.residuals(np.r_[0.0, P["da"], P["db"], np.log(P["fs"]), cv2.Rodrigues(R)[0].ravel(), t], [dk], 1, fsq.PRI0)[:-2]
    c_true = 0.5 * float(np.sum(np.where(e_true ** 2 <= 1, e_true ** 2, 2 * np.abs(e_true) - 1)))
    starts = fsq.camera_starts(P, dk, np.r_[cv2.Rodrigues(rand_rot(rng, 60.0) @ R)[0].ravel(), -t])
    for label, st in (("all starts", starts), ("without the model start", [x for x in starts if x[0] != "model"])):
        cam, cost, med, nm = fsq.fit_camera(P, dk, dsub, st)
        Rf = cv2.Rodrigues(cam[:3].reshape(3, 1))[0]
        er, et = fsq.rot_angle(Rf, R), np.linalg.norm(cam[3:] - t) / np.linalg.norm(t)
        assert cost <= c_true + 1e-6 and er < 0.5 and et < 0.1, (label, nm, er, et, cost, c_true)
        print(f"3 camera fit, useless model start + 20 % outliers, {label}: PASS (won by {nm} of {[n for n, _ in st]}, "
              f"rot err {er:.3f} deg, |dt|/|t| {et:.3f}, cost {cost:.2f} <= truth {c_true:.2f})")


class ExactFlow:
    """Stand-in for refine_mc.Flow: the flow of the plane between frame 0 and frame k for known cameras, all pixels valid."""
    def __init__(self, P, cams):
        self.P, self.cams, self.k = P, cams, 0

    def __call__(self, a, b):
        R, t = self.cams[self.k]; self.k += 1
        yy, xx = np.mgrid[0:H, 0:W]
        p0 = np.c_[xx.ravel(), yy.ravel()].astype(np.float64)
        q = exact_corr(self.P, R, t, p0)
        fl = (q - p0).reshape(H, W, 2)
        return torch.from_numpy(fl.astype(np.float32)), torch.ones(H, W, dtype=torch.bool)


def test_full_sequence():
    for fs in (1.07, 1.0):
        _full_sequence(fs)


def _full_sequence(fs):
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as td:
        for k in range(4):                                         # textured frames (textured_sample needs image gradient)
            cv2.imwrite(os.path.join(td, f"{k:02d}.png"), rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
        z = synth_z(rng, seq_dir=td, fs=fs)
        P = fsq.plane_of(z)
        true = [(rand_rot(rng, 3.0), rng.normal(size=3) * 0.08) for _ in range(3)]
        out, diag = fsq.full_sequence(z, ExactFlow(P, true), "synthetic")
        assert np.array_equal(out["depth_z"][0], fsq.flat_frame0(z))
        for k, (R, t) in enumerate(true):
            cam = out["rba_cams_rel"][k]
            Rf = cv2.Rodrigues(cam[:3].reshape(3, 1))[0]
            assert fsq.rot_angle(Rf, R) < 1e-3 and np.linalg.norm(cam[3:] - t) < 1e-3 * np.linalg.norm(t), (k, fsq.rot_angle(Rf, R))
            Dt, _, _ = fsq.plane_depth(P["n"], R, t, P["f"], P["c"], P["hw"])
            assert np.max(np.abs(out["depth_z"][k + 1] / Dt - 1)) < 1e-4
        rel = fsq.model_rel_cams({"cam_quats": out["cam_quats"].astype(np.float64), "cam_trans": out["cam_trans"].astype(np.float64)})
        for k, (R, t) in enumerate(true):                          # cam2world fields carry the same cameras (float32 storage)
            assert fsq.rot_angle(rel[k][0], R) < 1e-2 and np.linalg.norm(rel[k][1] - t) < 1e-4
        assert np.allclose(out["focal_px"], F0P * P["fs"]) and int(out["ra_flag"]) == 1 and float(out["rba_decision"]) == 0.0
        assert diag["out_cost_per_res_sub"] < 1e-6, diag["out_cost_per_res_sub"]
        rf = diag["refit"]
        assert rf["cost_per_res"] < 1e-3, rf
        if fs == 1.0:
            assert abs(rf["da"] - P["da"]) < 1e-3 and abs(rf["db"] - P["db"]) < 1e-3 and abs(rf["fs"] - P["fs"]) < 1e-3, rf
            assert max(rf["rot_vs_out_deg"]) < 0.05, rf
        d = json.loads(str(out["rba_fs_diag"]))
        assert len(d["frames"]) == 3 and all(f["fit"] == "plane_fixed" for f in d["frames"])
    print(f"4 full_sequence end to end, fs {fs}: PASS (refit da/db/fs {rf['da']:.4f}/{rf['db']:.4f}/{rf['fs']:.4f} vs saved "
          f"{P['da']:.4f}/{P['db']:.4f}/{P['fs']:.4f}, refit cost/res {rf['cost_per_res']:.1e}, refit vs output cams "
          f"{max(rf['rot_vs_out_deg']):.3f} deg / {max(rf['tdir_vs_out_deg']):.2f} deg)")


def test_regress():
    rng = np.random.default_rng(4)
    with tempfile.TemporaryDirectory() as td:
        ind = os.path.join(td, "in"); os.makedirs(ind)
        for i in range(40):
            z = synth_z(rng)
            z["rba_hyp"][5] = rng.choice([100.0, 4999.0, 5000.0, 5001.0, 2e4])
            z["rba_hyp"][6] = z["rba_hyp"][5] + rng.choice([-10.0, 0.0, 10.0])
            z["rba_regions"][:, 0] = rng.choice([0.1, 0.29, 0.3, 0.5], 9) if i % 3 else 0.1
            if i % 7 == 0:
                z["rba_regions"][2, 0] = np.nan
            if i % 5 == 0:
                z["rba_regions"][4] = [0.9, 99]                 # a high-gain region below the 100-point minimum
            z["rba_gate"] = np.int8(i % 4 != 0)
            if i == 39:                                         # single-frame output of refine_ba: no rba_* fields
                z = {"depth_z": z["depth_z"][:1], "ra_flag": np.int8(0), "focal_px": z["focal_px"][:1], "res": z["res"]}
            np.savez_compressed(os.path.join(ind, f"seq_{i:02d}.npz"), **z)
        class A: pass
        a = A(); a.in_dir = ind; a.out_json = os.path.join(td, "out", "r.json"); a.shard = 0; a.n_shards = 1; a.files = None
        os.makedirs(os.path.dirname(a.out_json))
        res = fsq.run_regress(a)
        assert res["ok"] and res["n_files"] == 40 and res["n_switch_mine"] == res["n_switch_apply"], {k: v for k, v in res.items() if k != "switched"}
        assert 0 < res["n_switch_mine"] < 39, res["n_switch_mine"]
    print(f"5 regress vs rba_apply.py: PASS ({res['n_switch_mine']} / 40 switched, 0 mismatches)")


if __name__ == "__main__":
    test_rotations(); test_plane(); test_camera_fit(); test_full_sequence(); test_regress()
    print("all tests PASS")
