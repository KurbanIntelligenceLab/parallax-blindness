"""Unit tests for E1c (e1c_planartrack.py): the E1b s estimator and target crop at both PlanarTrack frame sizes, and run detection.

  python -E -P test_e1c.py
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1b_pot210 as B
import e1c_planartrack as C


def test_s_both_orientations():
    """Noise-free synthetic windows: s recovered within 2 % in landscape and portrait (E1b selftest case, frame size switched)."""
    for W, H in ((1280, 720), (720, 1280)):
        C.set_size(W, H)
        rng = np.random.default_rng(1)
        for s_true in (0.01, 0.05, 0.2):
            for motion in ("lateral", "random"):
                P, _ = B.synth_case(rng, 1100.0, s_true, motion, 0.0, "cover")
                B._CACHE.clear()
                e = B.s_estimate({0: P[0], 1: P[1], 2: P[2], 3: P[3]}, [0, 1, 2, 3], 1100.0)
                assert abs(e["s"] / s_true - 1) < 0.02, (W, H, s_true, motion, e["s"])


def test_target_box_portrait():
    """An axis-aligned 500x700 target in a 720x1280 frame: largest square inside the 16 px eroded quad has side ~468, inside it."""
    C.set_size(720, 1280)
    q = np.array([[100, 300], [600, 300], [600, 1000], [100, 1000]], float)
    x0, y0, s = B.target_box([B.target_mask(q)])
    assert 460 <= s <= 470, s
    assert x0 >= 100 + 14 and x0 + s <= 600 - 14 and y0 >= 300 + 14 and y0 + s <= 1000 - 14, (x0, y0, s)   # 2 px raster (SC 0.5)


def test_runs():
    assert C.runs([0, 1, 1, 0, 1, 1, 1]) == [(1, 2), (4, 6)]
    assert C.runs([]) == []


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
