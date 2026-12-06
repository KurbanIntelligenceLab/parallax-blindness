"""Unit tests for refine_ba_match.py (CPU; run: python test_refine_ba_match.py).

Synthetic sequences on disk (160 x 160 frames, frame 0 a blurred random texture, frames 1-3 its warps by small homographies;
a model npz with a smooth frame-0 relief, focal 150 px, model cameras; meta.json with cameras) and a fake dense flow (the
projection of the model relief under small camera motions + seeded noise, with a seeded validity mask).
1. Equivalence: refine_ba.main (its Flow replaced by the fake flow) and refine_ba_match's pipeline fed by the same flow
   (FlowMatcher, through main() over two sequences, one rng per process) save identical fields, bit for bit.
2. LK: on the homography-warped frames the LK tracks of textured interior points match the true homography motion
   (median error < 0.05 px) and the forward-backward check keeps most of them.
3. Frame convention: frames with < 30 correspondences are left out (rba_info lists the kept frame indices); with no frame
   left the model is kept (gate 0, no rba_hyp).
4. lk_at_raft: from a corr file built like rba_oracle.py's (true flow + noise as "RAFT"), the RAFT and LK fits use the same
   common points, the RAFT-on-common fit equals a direct fit of the same data, and the parallax gain gamma is ~1 when
   both trackers see the same motion."""
import argparse, json, os, sys, tempfile
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refine_ba as rb
import refine_ba_match as bm

H = W = 160
F = 150.0


def homog(k):
    """Small homography of frame k (rotation-like shift + slight scale/shear)."""
    return np.array([[1 + 0.004 * k, 0.003 * k, 1.7 * k], [-0.002 * k, 1 - 0.003 * k, -1.1 * k], [1e-5 * k, -2e-5 * k, 1.0]])


def make_seq(root, name, seed):
    rng = np.random.default_rng(seed)
    sd = os.path.join(root, "stim", name); os.makedirs(sd, exist_ok=True)
    tex = cv2.GaussianBlur(rng.uniform(0, 255, (H, W, 3)).astype(np.float32), (0, 0), 1.6)
    tex = np.clip((tex - tex.mean()) * 3.0 + 128, 0, 255).astype(np.uint8)
    frames = [tex] + [cv2.warpPerspective(tex, homog(k), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                      for k in (1, 2, 3)]
    for k, im in enumerate(frames):
        cv2.imwrite(os.path.join(sd, f"{k:02d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    yy, xx = np.mgrid[0:H, 0:W]
    u, v = (xx - (W - 1) / 2) / F, (yy - (H - 1) / 2) / F
    D0 = (2.0 + 0.35 * np.sin(4 * u + seed) * np.cos(3 * v) + 0.3 * u).astype(np.float32)
    quats, trans = [np.array([0, 0, 0, 1.0])], [np.zeros(3)]
    for k in (1, 2, 3):
        rv = np.array([0.002, -0.003, 0.001]) * k
        R = cv2.Rodrigues(rv)[0]
        w = np.sqrt(max(1 + np.trace(R), 1e-12)) / 2
        quats.append(np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w]))
        trans.append(np.array([0.05 * k, 0.01 * k, 0.0]))
    z = {"depth_z": np.stack([D0] * 4), "conf": np.ones((4, H, W), np.float32), "focal_px": np.full(4, F, np.float32),
         "res": np.int64(W), "cam_quats": np.array(quats, np.float32), "cam_trans": np.array(trans, np.float32),
         "seq_dir": sd}
    key = sd.rstrip("/").replace("/", "__")[-180:]
    os.makedirs(os.path.join(root, "in", "vggt"), exist_ok=True)
    np.savez(os.path.join(root, "in", "vggt", key + ".npz"), **z)
    cams = [{"R_cw": np.eye(3).tolist(), "t_cw": [0.0, 0.0, 0.0]}]
    for k in (1, 2, 3):
        cams.append({"R_cw": cv2.Rodrigues(np.array([0.002, -0.003, 0.001]) * k)[0].tolist(), "t_cw": [-0.05 * k, -0.01 * k, 0.0]})
    json.dump({"cams": cams, "s": 0.05, "cls": "scene"}, open(os.path.join(sd, "meta.json"), "w"))
    return sd, key, D0


class FakeFlow:
    """Projection of a relief under small camera motions (+ seeded noise), with a seeded validity mask; frames are
    identified by call order (k = 1, 2, 3, 1, 2, 3, ...)."""
    def __init__(self, D0s):
        self.D0s, self.calls = D0s, 0

    def __call__(self, a, b):
        seq, k = self.calls // 3, self.calls % 3 + 1; self.calls += 1
        D0 = self.D0s[seq % len(self.D0s)]
        rng = np.random.default_rng(100 * seq + k)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        c = (W - 1) / 2
        Dt = D0 * (1 + 0.15 * np.sin(5 * xx / W))                      # true relief differs from the model's
        X = np.stack([(xx - c) / F * Dt, (yy - c) / F * Dt, Dt], -1)
        R = cv2.Rodrigues(np.array([0.004, -0.002, 0.003]) * k)[0]; t = np.array([0.06, -0.02, 0.01]) * k
        Xk = X @ R.T + t
        qx, qy = F * Xk[..., 0] / Xk[..., 2] + c, F * Xk[..., 1] / Xk[..., 2] + c
        fl = np.stack([qx - xx, qy - yy], -1) + rng.normal(0, 0.05, (H, W, 2))
        ok = (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1) & (rng.uniform(size=(H, W)) > 0.1)
        return torch.from_numpy(fl.astype(np.float32)), torch.from_numpy(ok)


def args(**kw):
    a = dict(n_corr=500, lam_sd=0.5, fs_sd=0.1, rot_margin_px=0.3, rot_abs_px=0.8, fit_max_px=1.5, lr_thresh=float("inf"),
             hyp_nfev=100, regions=3, min_frame_pts=30, res=W)
    a.update(kw)
    return argparse.Namespace(**a)


def same(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True)


def test_equivalence(tmp):
    s1, k1, D1 = make_seq(tmp, "tum-a_0001", 1); s2, k2, D2 = make_seq(tmp, "tum-b_0002", 2)
    lst = os.path.join(tmp, "list.txt"); open(lst, "w").write(s1 + "\n" + s2 + "\n")
    torch.cuda.get_device_name = lambda *x: "fake"
    rb.Flow = lambda device: FakeFlow([D1, D2])
    sys.argv = ["refine_ba.py", "--seq_list", lst, "--in_root", os.path.join(tmp, "in"), "--model", "vggt", "--out_root",
                os.path.join(tmp, "out"), "--out_model", "rb", "--res", str(W), "--n_corr", "500", "--decision", "select",
                "--lr_thresh", "inf", "--regions", "3", "--log_every", "1000"]
    rb.main()
    bm.MATCHERS["fake"] = lambda: bm.FlowMatcher(FakeFlow([D1, D2]))
    bm.main(["--matcher", "fake", "--seq_list", lst, "--in_root", os.path.join(tmp, "in"), "--out_root", os.path.join(tmp, "out"),
             "--out_model", "bm", "--res", str(W), "--n_corr", "500", "--log_every", "1000"])
    for key in (k1, k2):
        A = np.load(os.path.join(tmp, "out", "rb", key + ".npz"), allow_pickle=True)
        B = np.load(os.path.join(tmp, "out", "bm", key + ".npz"), allow_pickle=True)
        for f in bm.SMALL:
            assert f in A.files and f in B.files, f"{f} missing"
            assert same(A[f], B[f]), f"{key[-12:]} field {f} differs:\n{A[f]}\n{B[f]}"
        assert int(A["rba_gate"]) == 1, "the synthetic sequence should open the gate"
        assert B["match_n"].shape == (3, 4) and np.all(B["match_n"][:, 3] == 500)
    print("  equivalence: refine_ba.main == refine_ba_match (2 sequences, all fields bit-identical; gate open)")


def test_lk(tmp):
    sd, key, D0 = make_seq(tmp, "eth-c_0003", 3)
    ims = bm.load_frames(sd, W, hw=(H, W))
    m = bm.LKMatcher(); m.frame0(ims[0])
    for k in (1, 2, 3):
        p0, q, (nc, nk) = m(ims[0], ims[k])
        Hk = homog(k)
        t = cv2.perspectiveTransform(p0[:, None].astype(np.float64), Hk)[:, 0]
        inner = (p0[:, 0] > 12) & (p0[:, 0] < W - 13) & (p0[:, 1] > 12) & (p0[:, 1] < H - 13)
        err = np.linalg.norm(q - t, axis=1)
        assert np.median(err[inner]) < 0.05, f"frame {k}: LK median error {np.median(err[inner]):.3f} px"
        assert nk >= 0.8 * nc * inner.mean() - 5, f"frame {k}: only {nk} of {nc} kept"
    print(f"  LK: homography motion recovered (median error < 0.05 px), kept {nk}/{nc}")


class ListMatcher:
    name = "list"

    def __init__(self, per_frame):
        self.pf = per_frame

    def frame0(self, im0):
        pass

    def __call__(self, im0, imk):
        k = self.k
        self.k += 1
        p0, q = self.pf[k]
        return p0, q, (len(p0), len(p0))


def test_frames(tmp):
    sd, key, D0 = make_seq(tmp, "tum-d_0004", 4)
    z = dict(np.load(os.path.join(tmp, "in", "vggt", key + ".npz"), allow_pickle=True))
    ims = bm.load_frames(sd, W, hw=(H, W))
    fake = FakeFlow([D0])
    fm = bm.FlowMatcher(fake)
    pf = {}
    for k in (1, 2, 3):
        pf[k] = fm(ims[0], ims[k])[:2]
    pf[2] = (pf[2][0][:10], pf[2][1][:10])                      # frame 2: too few points
    lm = ListMatcher(pf); lm.k = 1
    out = bm.run_matched(z, sd, ims, lm, args(), np.random.default_rng(0))
    assert out["rba_info"][:, 0].tolist() == [1.0, 3.0], out["rba_info"]
    assert out["match_n"][:, 3].tolist() == [500, 10, 500] and out["cls_stats"].shape == (2, 6)
    assert out["ra_pose_err"][:, 0].tolist() == [1.0, 3.0]
    lm = ListMatcher({k: (v[0][:5], v[1][:5]) for k, v in pf.items()}); lm.k = 1
    out = bm.run_matched(z, sd, ims, lm, args(), np.random.default_rng(0))
    assert int(out["rba_gate"]) == 0 and int(out["ra_flag"]) == 0 and "rba_hyp" not in out
    print("  frames: < 30 points -> frame left out (rba_info frames [1, 3]); none left -> model kept (gate 0)")


def test_at_raft(tmp):
    sd, key, D0 = make_seq(tmp, "eth-e_0005", 5)
    z = dict(np.load(os.path.join(tmp, "in", "vggt", key + ".npz"), allow_pickle=True))
    ims = bm.load_frames(sd, W, hw=(H, W))
    D0g, f0, c, U, V, rho0, pc = rb.frame0_grid(z)
    rng = np.random.default_rng(7)
    P, FL, DP = [], [], []
    for k in (1, 2, 3):
        p0 = bm.textured_sample(ims[0], np.ones((H, W), bool))
        p0 = p0[rng.choice(len(p0), 400, replace=False)]
        t = cv2.perspectiveTransform(p0[:, None].astype(np.float64), homog(k))[:, 0]
        xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
        P.append(p0.astype(np.int16)); FL.append((t - p0 + rng.normal(0, 0.03, t.shape)).astype(np.float32))
        DP.append(z["depth_z"][0][yi, xi].astype(np.float32))
    cm = bm.model_cams(z, (1, 2, 3))
    cf = os.path.join(tmp, key + ".npz")
    np.savez(cf, seq_dir=sd, key=key, f0=f0, c=c, hw=np.array([H, W]), pc=pc, cam_model=np.array(cm),
             n=np.array([len(p) for p in P]), p0=np.concatenate(P), fl=np.concatenate(FL), d0=np.concatenate(DP))
    sd2, key2, out_r, out_l = bm.run_at_raft(cf, args())
    assert np.array_equal(out_r["match_n"], out_l["match_n"]) and np.all(out_l["match_n"][:, 2] > 300)
    pp = out_l["pp_frame"]
    assert np.all(np.abs(pp[:, 6] - 1) < 0.1) or np.all(pp[:, 7] < 0.5), pp     # same motion: gain ~1 (or no parallax)
    assert np.all(pp[:, 3] < 0.1), pp                                            # LK vs "RAFT" median displacement gap
    # RAFT-on-common equals a direct fit of the same data
    d = np.load(cf); frames, i = [], 0
    for kk, n in enumerate(d["n"]):
        p0 = d["p0"][i:i + n].astype(np.float64); qr = p0 + d["fl"][i:i + n].astype(np.float64)
        rho = 1.0 / np.maximum(d["d0"][i:i + n].astype(np.float64), 1e-6); i += n
        ql, ok = bm.lk_track(ims[0], ims[kk + 1], p0)
        frames.append((kk + 1, p0[ok], qr[ok], rho[ok]))
    cam_all = {"pc": pc, "cams": {k + 1: d["cam_model"][k].astype(np.float64) for k in range(3)}}
    ref = bm.fit_frames(sd, frames, cam_all, (H, W), f0, c, args())
    for f in ("rba_hyp", "rba_regions", "rba_info", "rba_gate"):
        assert same(ref[f], out_r[f]), f
    print(f"  lk_at_raft: common points {out_l['match_n'][:, 2].tolist()}, gamma {np.round(pp[:, 6], 3).tolist()}, "
          f"RAFT-on-common == direct fit")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test_equivalence(tmp)
        test_lk(tmp)
        test_frames(tmp)
        test_at_raft(tmp)
    print("all tests passed")
