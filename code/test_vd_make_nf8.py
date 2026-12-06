"""Unit test of vd_make_nf8.build (V1)."""
import vd_make_nf8 as M

def test_build():
    S = "/N/scratch/x/stim/nf8"; D = "/N/project/y/v1/stim_nf8"
    subset = {"pairs": [{"pid": "a|0.1", "rn": {"scene": "o/s", "print": "o/p"}, "raw": {"scene": "o/rs", "print": "o/rp"}, "s": 0.1},
                        {"pid": "b|0.1", "rn": {"scene": "o/s2", "print": "o/p2"}, "raw": {"scene": "o/rs2", "print": "o/rp2"}, "s": 0.1}]}
    idx = [{"pid": "a|0.1", "ok": True, "rn": {"scene": f"{S}/rn/scene/a", "print": f"{S}/rn/print/a"},
            "raw": {"scene": f"{S}/raw/scene/a", "print": f"{S}/raw/print/a"}},
           {"pid": "b|0.1", "ok": False, "rn": {"scene": "-", "print": "-"}, "raw": {"scene": "-", "print": "-"}}]
    out, copy = M.build(subset, idx, S, D)
    assert out["n_pairs"] == 1 and out["missing"] == ["b|0.1"] and out["pairs"][0]["nf"] == 8
    assert out["pairs"][0]["rn"]["scene"] == f"{D}/rn/scene/a" and out["pairs"][0]["s"] == 0.1
    assert copy == ["rn/print/a", "rn/scene/a"]

if __name__ == "__main__":
    test_build(); print("1 tests passed")
