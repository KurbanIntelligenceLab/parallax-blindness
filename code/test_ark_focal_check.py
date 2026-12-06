"""Unit tests for ark_focal_check.py: the pixel maps invert each other, and the simulated rotation residual is ~0 with the
right camera and grows with a focal or principal-point error."""
import numpy as np
from ark_focal_check import upright, stored, model_to_raw, raw_to_model, gt_on_grid, pure_rotation_pairs, rhos, rodrigues


def test_maps_invert():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 470, (50, 2))
    for k in range(4):
        assert np.allclose(stored(upright(p, k), k), p)
        crop = [37, 0, 517, 480] if k in (0, 2) else [0, 61, 480, 541]
        q = rng.uniform(0, 518, (50, 2))
        assert np.allclose(raw_to_model(model_to_raw(q, crop, k), crop, k), q)


def test_rho_zero_with_right_camera_and_grows_with_errors():
    K = np.array([[531.6, 0, 321.1], [0, 531.6, 238.1], [0, 0, 1.0]])
    Rs = np.stack([np.eye(3), rodrigues(np.array([0.0, 0.03, 0.01])), rodrigues(np.array([0.01, 0.05, 0.0])),
                   rodrigues(np.array([0.0, 0.07, 0.02]))])
    crop = [0, 0, 480, 480]                            # principal point ~80 px left of the crop centre
    f_gt, pp = gt_on_grid(K, crop, 0)
    r_ok, _, _ = rhos(K, Rs, crop, 0, f_gt)
    assert r_ok["D"] < 1e-6, r_ok
    assert r_ok["C"] > r_ok["D"]                       # centre principal point costs something
    r_bad, _, _ = rhos(K, Rs, crop, 0, f_gt / 2.2)     # model focal 2.2 x too short
    assert r_bad["A"] > r_bad["B"] - 1e-9 and r_bad["A"] > 0.8, r_bad
    crop_c = [80, 0, 560, 480]                         # centred crop: principal point at the centre
    r_c, _, pp_c = rhos(K, Rs, crop_c, 0, f_gt)
    assert abs(pp_c[0] - 258.5) < 2.5 and r_c["C"] < 0.2, (pp_c, r_c)


if __name__ == "__main__":
    test_maps_invert(); test_rho_zero_with_right_camera_and_grows_with_errors(); print("2 / 2 PASS")
