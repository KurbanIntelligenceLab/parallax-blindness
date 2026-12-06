"""Unit tests for h12_real_flat.py: Wilson intervals (the AI report's phone values), the floor criterion, the cluster bootstrap,
and a regression against the published Table 4 / report numbers recomputed from the same records."""
import json, os, subprocess, sys, tempfile
import numpy as np
import h12_real_flat as H


def test_wilson():
    for (k, n), (lo, hi) in (((13, 16), (0.57, 0.93)), ((0, 16), (0.0, 0.19)), ((8, 17), (0.26, 0.69))):
        a, b = H.wilson(k, n)
        assert abs(a - lo) < 0.006 and abs(b - hi) < 0.006, (k, n, a, b)


def test_floor_rule():
    r = np.array([0.009, 0.011, 0.03, 0.03]); g = np.array([np.nan, np.nan, 0.05, 0.07])
    assert H.f3d(r, g).tolist() == [False, True, True, False]       # q = r / max(r_GT, 0.02) > 0.5


def test_boot_constant():
    x = np.ones(20); g = np.repeat(np.arange(5), 4)
    assert H.boot(lambda v: v.mean(), (x,), g) == [1.0, 1.0]


def test_reproduces_table4():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "h12_real_flat.py"), "--out", d],
                       check=True, capture_output=True)
        S = {x["set"]: x for x in json.load(open(os.path.join(d, "h12_real_flat.json")))["sets"]}
    assert S["3DVI stereo paper"]["n_switch"] == 24 and S["3DVI stereo paper"]["n"] == 104          # 23 %
    assert S["3DVI stereo posters"]["n_switch"] == 69 and S["3DVI stereo posters"]["n"] == 153      # 45 %
    x = S["3DVI stereo all"]
    assert round(x["median_ratio_before"], 1) == 7.4 and round(x["median_ratio_after"], 1) == 3.1   # Table 4 "7.4 -> 3.1"
    assert S["PlanarTrack s>=0.04"]["n_switch"] == 31 and S["PlanarTrack s>=0.04"]["n"] == 281        # 11 %
    assert S["Phone: room on a monitor"]["n_switch"] == 8 and S["Phone: room on a paper print"]["n_switch"] == 13
    assert S["Phone: real rooms"]["n_switch"] == 0


if __name__ == "__main__":
    test_wilson(); test_floor_rule(); test_boot_constant(); test_reproduces_table4(); print("test_h12_real_flat: 4 tests PASS")
