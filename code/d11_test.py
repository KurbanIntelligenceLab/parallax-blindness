"""Unit tests of the D11 flicker measures (d11_eval.pairs / group_stats) and of the phone sliding layout (d11_windows).

  python d11_test.py      -> prints PASS lines, raises on failure
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d11_eval import group_stats, pairs
from d11_windows import phone_gap, phone_starts


def rows_of(seq, decisions, starts=None, redraw=None):
    starts = starts if starts is not None else list(range(len(decisions)))
    return [{"seq": seq, "start": s, "k2": d, "k2_b": (redraw[i] if redraw is not None else d), "frozen": d, "k2_outcome": "x"}
            for i, (s, d) in enumerate(zip(starts, decisions))]


def main():
    # video A: F F T T F -> adjacent changes 2 of 4; video B: all T -> 0 of 3
    R = rows_of("A", [False, False, True, True, False]) + rows_of("B", [True] * 4)
    p = pairs(R, 1)
    assert len(p) == 7 and sum(c for _, c in p) == 2, p
    st = group_stats(R, 2)
    assert abs(st["flicker"]["rate"] - 2 / 7) < 1e-12 and st["flicker"]["n"] == 7
    # lag 2: A: (0,2) F/T, (1,3) F/T, (2,4) T/F -> 3 of 3; B: (0,2),(1,3) -> 0 of 2
    assert st["flicker_lagg"]["n"] == 5 and st["flicker_lagg"]["count"] == 3
    assert st["video_any"] == 2 and st["video_majority"] == 1          # A 2/5 flattened, B 4/4
    print("PASS pairs / flicker / per-video counts")
    # a gap in the starts (window 2 not built) breaks adjacency
    R = rows_of("C", [False, True, True], starts=[0, 1, 3])
    assert len(pairs(R, 1)) == 1, pairs(R, 1)
    print("PASS gap breaks adjacency")
    # redraw: decision differs between pass A and B in 1 of 4 windows
    R = rows_of("D", [True, True, False, False], redraw=[True, False, False, False])
    st = group_stats(R, 0)
    assert st["redraw"]["count"] == 1 and st["redraw"]["n"] == 4 and st["flicker_lagg"] is None
    print("PASS redraw")
    # phone layout: n = 78 -> g 19, starts 0..20; last window ends at frame n-1
    g, s = phone_starts(78)
    assert g == phone_gap(78) == 19 and s[0] == 0 and s[-1] + 3 * g == 77 and len(s) == 21
    for n in (30, 36, 47, 158):
        g, s = phone_starts(n)
        assert s[-1] + 3 * g <= n - 1 and len(s) == n - 3 * g
    print("PASS phone layout")


if __name__ == "__main__":
    main()
