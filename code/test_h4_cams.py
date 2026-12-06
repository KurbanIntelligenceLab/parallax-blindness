"""Unit tests for h4_cams.py on synthetic windows written as real npz / meta files: the model's cameras built from the GT give
0 error; a candidate rotated by a known angle gives that angle; the cost cue picks the cheaper candidate; the direction error is
NaN at s = 0; set labels follow f8b_eval."""
import json, os, tempfile
import numpy as np
from scipy.spatial.transform import Rotation
import h4_cams as H


def make(tmp, s, rng, perturb_deg=2.0):
    V = 4
    Rg = [np.eye(3)] + [Rotation.from_rotvec(rng.normal(0, 0.1, 3)).as_matrix() for _ in range(V - 1)]
    tg = [np.zeros(3)] + [(rng.normal(0, 1, 3) * s) for _ in range(V - 1)]
    # model cam2world from the GT relative cameras: R_c2w = R_k^T, centre = -R_k^T t_k (frame 0 = world)
    quats = np.stack([Rotation.from_matrix(R.T).as_quat() for R in Rg]).astype(np.float32)
    trans = np.stack([-R.T @ t for R, t in zip(Rg, tg)]).astype(np.float32)
    sd = os.path.join(tmp, "f1_ood_v2_rn", "print", f"tum-fr1-desk_00{int(s * 100)}")
    os.makedirs(sd, exist_ok=True)
    meta = {"s": s, "cls": "print", "cams": [{"R_cw": R.tolist(), "t_cw": t.tolist()} for R, t in zip(Rg, tg)]}
    json.dump(meta, open(os.path.join(sd, "meta.json"), "w"))
    b = f"x__f1_ood_v2_rn__print__s{s:.4f}__tum.npz"
    np.savez(os.path.join(tmp, "dec_" + b), cam_quats=quats, cam_trans=trans, seq_dir=sd)
    ax = np.array([0.0, 0.0, 1.0]) * np.radians(perturb_deg)
    Rz = Rotation.from_rotvec(ax).as_matrix()                                     # candidate 0: every rotation off by 2 deg
    c0 = [np.r_[Rotation.from_matrix(Rz @ R).as_rotvec(), t] for R, t in zip(Rg[1:], tg[1:])]
    c1 = [np.r_[Rotation.from_matrix(R).as_rotvec(), 2.0 * t] for R, t in zip(Rg[1:], tg[1:])]   # exact up to scale
    tw = {"candidates": [{"name": "current", "cams": np.array(c0).tolist(), "cost_total": 10.0, "rot_vs_model": [0.1] * 3},
                         {"name": "twin1", "cams": np.array(c1).tolist(), "cost_total": 5.0, "rot_vs_model": [0.2] * 3}], "n_seeds": 1}
    np.savez(os.path.join(tmp, "full_" + b), rba_fullseq=1, rba_twins=json.dumps(tw))
    return b, meta


def test_window_row():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        b, meta = make(tmp, 0.08, rng)
        z = np.load(os.path.join(tmp, "dec_" + b), allow_pickle=True)
        zo = np.load(os.path.join(tmp, "full_" + b), allow_pickle=True)
        r = H.window_row(z, zo, b, meta)
        assert r["set"] == "oodtum" and r["cls"] == "print" and r["pick"] == 1 and r["n_cand"] == 2, r
        assert r["rot_b"] < 1e-3 and r["tdir_b"] < 0.05, r                     # float32 storage of the model cameras
        assert abs(r["rot_c0"] - 2.0) < 1e-6, r
        assert r["rot_o"] < 1e-6 and r["tdir_o"] < 1e-6, r


def test_s0_direction_nan():
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        b, meta = make(tmp, 0.0, rng)
        z = np.load(os.path.join(tmp, "dec_" + b), allow_pickle=True)
        zo = np.load(os.path.join(tmp, "full_" + b), allow_pickle=True)
        r = H.window_row(z, zo, b, meta)
        assert np.isnan(r["tdir_b"]) and np.isnan(r["tdir_o"]) and r["rot_o"] < 1e-6, r


def test_set_labels():
    assert H.set_of("eth-cables1_0034", "/x/f1_ood_v2_rn/print/eth-cables1_0034", "a") == "oodeth"
    assert H.set_of("tum-fr1-desk_0001", "/x/f1_ood_v2/print/tum-fr1-desk_0001", "a__f1_ood_v2__b") == "oodtum_raw"
    assert H.set_of("spp-5ee7c22ba0_0305", "/x/f1_e2_rn/traj/print/spp", "a") == "spp"


if __name__ == "__main__":
    test_window_row(); test_s0_direction_nan(); test_set_labels(); print("test_h4_cams: 3 tests PASS")
