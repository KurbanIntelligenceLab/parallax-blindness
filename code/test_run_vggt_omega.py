"""Unit test for run_vggt_omega.py's camera conversion: VGGT-Omega camera-from-world [R | T] -> (cam_quats, cam_trans) must give,
through the pipeline's own readers (refine_mc.quat_to_R, refine_ba's relative pose Rk = Rm[k]^T Rm[0], tk = Rm[k]^T (t0 - tk)),
exactly the relative motion frame 0 -> k of the original extrinsics (R_k R_0^T, T_k - R_k R_0^T T_0)."""
import numpy as np
from scipy.spatial.transform import Rotation

from refine_mc import quat_to_R
from run_vggt_omega import w2c_to_c2w, mat_to_quat_xyzw


def test_relative_pose():
    rng = np.random.default_rng(0)
    for _ in range(20):
        V = 4
        R = Rotation.random(V, random_state=rng.integers(1 << 30)).as_matrix()
        T = rng.normal(0, 1, (V, 3))
        Rc, C = w2c_to_c2w(R, T)
        q = mat_to_quat_xyzw(Rc).astype(np.float64)
        Rm = [quat_to_R(qq) for qq in q]
        for k in range(1, V):
            Rk_pipe = Rm[k].T @ Rm[0]; tk_pipe = Rm[k].T @ (C[0] - C[k])
            Rk_true = R[k] @ R[0].T; tk_true = T[k] - R[k] @ R[0].T @ T[0]
            assert np.allclose(Rk_pipe, Rk_true, atol=1e-5), (Rk_pipe, Rk_true)
            assert np.allclose(tk_pipe, tk_true, atol=1e-5), (tk_pipe, tk_true)


def test_points_roundtrip():
    """A world point seen by camera k: R_k X + T_k must equal Rm[k]^T (X - C_k) with the saved camera-to-world pose."""
    rng = np.random.default_rng(1)
    R = Rotation.random(3, random_state=7).as_matrix(); T = rng.normal(0, 1, (3, 3)); X = rng.normal(0, 3, 3)
    Rc, C = w2c_to_c2w(R, T)
    Rm = [quat_to_R(qq) for qq in mat_to_quat_xyzw(Rc).astype(np.float64)]
    for k in range(3):
        assert np.allclose(R[k] @ X + T[k], Rm[k].T @ (X - C[k]), atol=1e-5)


if __name__ == "__main__":
    test_relative_pose(); test_points_roundtrip(); print("test_run_vggt_omega: 2 tests PASS")
