"""Unit tests of vd_eval.summarize (V1): P(3D) indicator, pooling s >= 0.04, scene relief filter, rule application, paired cost."""
import numpy as np
import vd_eval as E


def toy():
    s = np.repeat([0.0, 0.04, 0.08, 0.16], 40).astype(float)                    # 4 levels x (20 scene + 20 print) rows
    cls = np.tile(np.repeat(["scene", "print"], 20), 4)
    group = np.array([f"g{i % 10}" for i in range(len(s))])
    rel = np.where(cls == "scene", 0.05, 0.05); rel[:5] = 0.001                  # five near-planar scenes at s = 0
    q = np.where(cls == "scene", 1.0, 0.9)                                      # everything read as 3D at first
    sw = (cls == "print") & (s >= 0.04)                                         # the rule flattens all prints at s >= 0.04
    sw[np.where((cls == "scene") & (s == 0.16))[0][:2]] = True                  # and 2 scenes at s = 0.16
    return q, cls, s, rel, group, sw


def test_pooled_and_rule():
    q, cls, s, rel, group, sw = toy()
    S = E.summarize(q, cls, s, rel, group, sw)
    p = S["pooled"]
    assert p["print_base"][0] == 1.0 and p["print_base"][3] == 60              # s >= 0.04: 3 levels x 20 prints
    assert p["print_rule"][0] == 0.0 and p["print_flattened"][0] == 1.0
    assert abs(p["scene_rule"][0] - (58 / 60)) < 1e-12 and abs(p["scene_drop"][0] - 2 / 60) < 1e-12
    assert S["per_s"]["0"]["scene_base"][3] == 15                               # near-planar scenes excluded (rel < 0.02)
    assert S["per_s"]["0"]["print_base"][3] == 20


def test_nan_rows_excluded_and_ci_order():
    q, cls, s, rel, group, sw = toy()
    q = q.copy(); q[(cls == "print") & (s == 0.08)][:5]
    q[np.where((cls == "print") & (s == 0.08))[0][:4]] = np.nan
    S = E.summarize(q, cls, s, rel, group, None)
    assert S["per_s"]["0.08"]["print_base"][3] == 16
    lo, hi = S["pooled"]["print_base"][1:3]
    assert lo <= S["pooled"]["print_base"][0] <= hi
    assert "print_rule" not in S["pooled"]


def test_threshold_is_strict_half():
    q = np.array([0.5, 0.5001, 0.4999, 2.0] * 10); n = len(q)
    S = E.summarize(q, np.array(["print"] * n), np.full(n, 0.08), np.full(n, 0.1), np.array([f"g{i}" for i in range(n)]), None)
    assert abs(S["pooled"]["print_base"][0] - 0.5) < 1e-12


if __name__ == "__main__":
    k = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); k += 1; print("ok", name)
    print(f"{k} tests passed")
