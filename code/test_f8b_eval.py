"""Unit tests for f8b_eval.py metrics (numpy only; run: python test_f8b_eval.py).
1. plane_err: 0 for a prediction equal to the GT up to scale; NaN pixels are excluded and counted; a 10 % slanted error gives the
   expected median relative error.
2. seq_depth: delta < 1.25 = 1 and AbsRel = 0 for a scaled copy; NaN share reported.
"""
import numpy as np
import f8b_eval as E


def test_plane_err():
    rng = np.random.default_rng(0)
    G = rng.uniform(1, 3, (40, 50))
    e, nan = E.plane_err(2.5 * G, G)
    assert e < 1e-12 and nan == 0
    P = 2.5 * G; P[:5] = np.nan
    e, nan = E.plane_err(P, G)
    assert e < 1e-12 and abs(nan - 5 / 40) < 1e-12
    yy, xx = np.mgrid[0:40, 0:50]
    P = G * (1 + 0.1 * (xx - 24.5) / 24.5)                      # relative error rising linearly to +-10 % across the image
    e, _ = E.plane_err(P, G)
    assert 0.04 < e < 0.06, e
    print("1 plane_err: PASS")


def test_seq_depth():
    rng = np.random.default_rng(1)
    G = rng.uniform(1, 3, (4, 30, 40))
    d, ar, nan = E.seq_depth(0.7 * G, G)
    assert d == 1.0 and ar < 1e-12 and nan == 0
    D = 0.7 * G; D[2, :3] = np.nan
    d, ar, nan = E.seq_depth(D, G)
    assert d == 1.0 and ar < 1e-12 and abs(nan - 3 * 40 / G.size) < 1e-12
    print("2 seq_depth: PASS")


if __name__ == "__main__":
    test_plane_err(); test_seq_depth()
    print("all tests PASS")
