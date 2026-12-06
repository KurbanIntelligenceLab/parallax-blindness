"""Unit tests for the F8b additions to rba_fullseq.py (twin candidates, offline cue, NaN horizon; no GPU, no RAFT;
run: python test_rba_twins.py). Synthetic sequences of test_rba_fullseq.py (96 x 128 grid, exact "flow").
1. homography_solutions: the input (plane, camera) is among the decompositions; every solution reproduces the homography and
   keeps the family's gauge n'_z = n_z.
2. candidate_output: candidate 0 (the saved flat fit and its cameras) gives rba_apply's frame 0 bit for bit and the frames of
   full_sequence; horizon "nan" puts NaN exactly where relief_depth / plane_depth clamp, nowhere else.
3. Twin recovery: the TRUE plane is A, but the saved flat fit is its twin B (as if the flat fit had picked the wrong member);
   with the flow of A, full_sequence(twins=True) finds a candidate whose frame-0 depth matches A (< 0.5 %) and whose cameras
   match the true ones; with the model's cameras near the truth, the model_rot cue picks it; its robust cost is not above B's.
4. pick_candidate: "current" keeps 0; "both" switches only when model_rot and cost agree.
"""
import os, tempfile
import numpy as np
import cv2
import rba_fullseq as fsq
from refine_ba import relief_depth
from test_rba_fullseq import synth_z, rand_rot, ExactFlow, H, W


def test_solutions():
    rng = np.random.default_rng(0)
    P = fsq.plane_of(synth_z(rng))
    K = np.array([[P["f"], 0, P["c"][0]], [0, P["f"], P["c"][1]], [0, 0, 1.0]])
    for _ in range(20):
        R, t = rand_rot(rng, 4.0), rng.normal(size=3) * 0.1
        Hm = K @ (R + np.outer(t, P["n"])) @ np.linalg.inv(K); Hm /= np.linalg.norm(Hm)
        sols = fsq.homography_solutions(P, R, t)
        assert any(fsq.rot_angle(Ri, R) < 1e-4 and np.allclose(ti, t, atol=1e-6) and np.allclose(ni, P["n"], atol=1e-6)
                   for ni, Ri, ti in sols), "input solution missing"
        for ni, Ri, ti in sols:
            assert abs(ni[2] - P["n"][2]) < 1e-12
            Hs = K @ (Ri + np.outer(ti, ni)) @ np.linalg.inv(K); Hs /= np.linalg.norm(Hs)
            assert min(np.abs(Hs - Hm).max(), np.abs(Hs + Hm).max()) < 1e-6
    print("1 homography_solutions: PASS")


def write_frames(td, rng):
    for k in range(4):
        cv2.imwrite(os.path.join(td, f"{k:02d}.png"), rng.integers(0, 255, (H, W, 3), dtype=np.uint8))


def test_candidate_output():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as td:
        write_frames(td, rng)
        z = synth_z(rng, seq_dir=td, da=0.9, db=-0.02, fs=1.0)              # steep slant: the plane's horizon is in the frame
        P = fsq.plane_of(z)
        true = [(rand_rot(rng, 2.0), np.array([0.06, 0.01, 0.0]) * (k + 1)) for k in range(3)]
        out, _ = fsq.full_sequence(z, ExactFlow(P, true), "t2", refit=False)
        cand = {"da": P["da"], "db": P["db"], "fs": P["fs"], "cams": out["rba_cams_rel"]}
        D, rel, _ = fsq.candidate_output(z, cand, "clamp")
        assert np.array_equal(D[0], fsq.flat_frame0(z)) and np.array_equal(D, out["depth_z"])
        Dn, _, _ = fsq.candidate_output(z, cand, "nan")
        clamp = D >= fsq.CLAMP_DEPTH
        assert clamp[0].sum() > 0, "test needs a horizon inside frame 0"
        assert np.array_equal(np.isnan(Dn), clamp) and np.array_equal(Dn[~clamp], D[~clamp])
        out2, _ = fsq.full_sequence(z, ExactFlow(P, true), "t2", refit=False, horizon="nan")
        assert np.array_equal(np.isnan(out2["depth_z"]), clamp)
    print(f"2 candidate_output = full_sequence / rba_apply frame 0; NaN horizon exact ({int(clamp.sum())} px): PASS")


def test_twin_recovery():
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as td:
        write_frames(td, rng)
        z = synth_z(rng, seq_dir=td, da=0.10, db=0.05, fs=1.0)
        PA = fsq.plane_of(z)                                                 # the true plane A
        tdir = np.array([0.8, 0.3, 0.2]); tdir /= np.linalg.norm(tdir)
        true = [(rand_rot(rng, 1.5), tdir * a) for a in (0.08, 0.12, 0.16)]
        # the twin B of A seen from frame 1, written as the saved flat fit (the wrong member of the pair)
        sols = fsq.homography_solutions(PA, true[0][0], true[0][1])
        nB = [ni for ni, Ri, ti in sols if np.linalg.norm(ni - PA["n"]) > 1e-3][0]
        z["rba_hyp_params"] = z["rba_hyp_params"].copy()
        z["rba_hyp_params"][1] = [0.0, nB[0] - PA["pc"][0] * PA["fs"], nB[1] - PA["pc"][1] * PA["fs"], PA["fs"]]
        # the model's cameras = the truth with a small rotation error (the model's rotations are decent, its translations are not)
        Rw = [np.eye(3)] + [Rk.T @ rand_rot(rng, 0.2) for Rk, _ in true]
        tw = [np.zeros(3)] + [-(Rw[k + 1] @ true[k][1]) + rng.normal(size=3) * 0.05 for k in range(3)]
        z["cam_quats"] = np.stack([fsq.R_to_quat(R) for R in Rw]).astype(np.float32); z["cam_trans"] = np.stack(tw).astype(np.float32)
        out, _ = fsq.full_sequence(z, ExactFlow(PA, true), "t3", refit=False, twins=True)
        import json
        tws = json.loads(str(out["rba_twins"]))
        cands = tws["candidates"]
        assert len(cands) >= 2, tws
        PB = fsq.plane_of(z)
        DA = relief_depth(PB["rho0"], PB["U"], PB["V"], PB["pc"], 0.0, PA["da"], PA["db"], PA["fs"])
        diff = [fsq.frame0_rel_diff(PB, c, {"da": PA["da"], "db": PA["db"], "fs": PA["fs"]}) for c in cands]
        iA = int(np.argmin(diff))
        assert iA != 0 and diff[iA] < 0.005, diff
        cA = cands[iA]
        for k, (R, t) in enumerate(true):
            c = np.asarray(cA["cams"][k])
            assert fsq.rot_angle(cv2.Rodrigues(c[:3].reshape(3, 1))[0], R) < 0.05 and fsq.dir_angle(c[3:], t) < 0.5
        assert cA["cost_total"] <= cands[0]["cost_total"] + 1e-6, (cA["cost_total"], cands[0]["cost_total"])
        assert fsq.pick_candidate(cands, "model_rot") == iA
        print(f"3 twin recovery: PASS ({len(cands)} candidates, frame-0 depth of the recovered plane within {diff[iA]:.1e}; "
              f"cost current {cands[0]['cost_total']:.3g} vs recovered {cA['cost_total']:.3g}; model_rot -> {iA}, cost -> "
              f"{fsq.pick_candidate(cands, 'cost')})")


def test_pick():
    c = [{"rot_vs_model": [1.0], "cost_total": 1.0}, {"rot_vs_model": [0.5], "cost_total": 2.0}, {"rot_vs_model": [2.0], "cost_total": 0.5}]
    assert fsq.pick_candidate(c, "current") == 0 and fsq.pick_candidate(c, "model_rot") == 1 and fsq.pick_candidate(c, "cost") == 2
    assert fsq.pick_candidate(c, "both") == 0
    c[1]["cost_total"] = 0.1
    assert fsq.pick_candidate(c, "both") == 1 and fsq.pick_candidate(c[:1], "model_rot") == 0
    print("4 pick_candidate: PASS")


if __name__ == "__main__":
    test_solutions(); test_candidate_output(); test_twin_recovery(); test_pick()
    print("all tests PASS")
