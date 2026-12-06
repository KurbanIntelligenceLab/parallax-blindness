"""Unit tests for e1d_oulu.py (numpy / cv2; run: python test_e1d_oulu.py). Synthetic inputs only, no OULU data.

1. crop_box: side = M_SIDE x IED, centre OFF_DOWN x IED below the eye midpoint (also for a rolled face), shifted inside the frame.
2. ellipse_mask: area of the face ellipse on the 518 grid = pi a b (< 1 %); the grid and point versions agree; window_frames.
3. s_from_tracks on noise-free planar tracks: s recovered to < 1 % for s in {0.01, 0.05, 0.15}, ~0 for a pure rotation.
4. sheet_check on a synthetic textured video: a sheet that slides over a static background, the crop inside the sheet ->
   outlier share ~0 in the face and ring, high outside; the crop across the sheet edge -> high ring share.
5. e1d_eval.auroc against a brute-force count (ties 1/2); paired AUROC and paired P(3D) difference on a hand-made set of triples.
"""
import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1d_oulu as E


def test_crop():
    L, R = np.array([400.0, 800.0]), np.array([600.0, 800.0])
    box, sh = E.crop_box(L, R, 1080, 1920)
    assert box[2] == 600 and not sh
    assert abs(box[0] + 300 - 500) <= 1 and abs(box[1] + 300 - (800 + 0.5 * 200)) <= 1, box
    th = np.radians(30)                                                    # rolled face: centre along the rotated down vector
    L2, R2 = np.array([500.0, 800.0]) - 100 * np.array([np.cos(th), np.sin(th)]), np.array([500.0, 800.0]) + 100 * np.array([np.cos(th), np.sin(th)])
    box2, _ = E.crop_box(L2, R2, 1080, 1920)
    c = np.array([box2[0] + 300, box2[1] + 300]); exp = np.array([500.0, 800.0]) + 100 * np.array([-np.sin(th), np.cos(th)])
    assert np.linalg.norm(c - exp) <= 1.5, (c, exp)
    box3, sh3 = E.crop_box(np.array([20.0, 50.0]), np.array([220.0, 50.0]), 1080, 1920)
    assert sh3 and box3[0] == 0 and box3[1] == 0
    print("1 crop box: ok")


def test_mask():
    L, R = np.array([400.0, 800.0]), np.array([600.0, 800.0])
    box, _ = E.crop_box(L, R, 1080, 1920)
    ep = E.ellipse_params(L, R, box)
    m = E.ellipse_mask(ep, 518, 518)
    area = np.pi * ep[2] * ep[3]
    assert abs(m.sum() / area - 1) < 0.01, (m.sum(), area)
    yy, xx = np.mgrid[0:518, 0:518]
    mp = E.ellipse_mask(ep, 0, 0, np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5]).reshape(518, 518)
    assert (mp == m).all()
    assert m[:, :5].sum() == 0 and m[:, -5:].sum() == 0 and m[:5].sum() == 0 and m[-5:].sum() == 0   # inside the crop
    assert E.window_frames(0, 151) == [0, 50, 100, 150] and E.window_frames(3, 121) == [3, 42, 81, 120]
    print(f"2 mask: area ratio {m.sum() / area:.4f}, window frames ok")


def test_s():
    rng = np.random.default_rng(1)
    for s_true in (0.01, 0.05, 0.15):
        for motion in ("lateral", "forward", "random"):
            p0, tr, box, _ = E.synth_tracks(rng, s_true, motion, 0.0, False)
            e = E.s_from_tracks(p0, tr, 3, E.F_ASSUMED, 1080, 1920, box)
            assert abs(e["s"] / s_true - 1) < 0.01, (s_true, motion, e)
    p0, tr, box, _ = E.synth_tracks(rng, 0.0, "lateral", 0.0, False)
    e = E.s_from_tracks(p0, tr, 3, E.F_ASSUMED, 1080, 1920, box)
    assert e["s"] < 1e-4, e
    print("3 s estimator (noise-free plane): ok")


def synth_video(edge_x):
    """3 frames 1920 x 1080 (portrait): a textured sheet x < edge_x sliding right 4 px per frame over a static textured background."""
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (1920, 1400)).astype(np.uint8), (0, 0), 2.0)
    bg = cv2.GaussianBlur(rng.integers(0, 255, (1920, 1080)).astype(np.uint8), (0, 0), 2.0)
    gs = {}
    for k in range(4):
        sh = 4 * k
        im = bg.copy()
        im[:, :edge_x] = tex[:, 100 - sh:100 - sh + edge_x]
        gs[k] = im
    return gs


def test_sheet():
    L, R = np.array([300.0, 800.0]), np.array([500.0, 800.0])
    box, _ = E.crop_box(L, R, 1080, 1920)                                  # x 100 .. 700
    ep = E.ellipse_params(L, R)
    res_in = E.sheet_check(synth_video(800), [0, 1, 2, 3], ep, box)        # crop inside the sheet (edge at x = 800)
    assert res_in["ok"] and res_in["out_face"] < 0.05 and res_in["out_ring"] < 0.05 and res_in["out_outside"] > 0.3, res_in
    res_x = E.sheet_check(synth_video(620), [0, 1, 2, 3], ep, box)         # sheet edge inside the crop (right of the face)
    assert res_x["out_ring"] > 0.10 and res_x["out_face"] < 0.05, res_x
    print(f"4 sheet check: inside ring {res_in['out_ring']:.3f} outside {res_in['out_outside']:.3f}; across ring {res_x['out_ring']:.3f}")


def test_eval_metrics():
    import e1d_eval as V
    assert V.auroc([3, 4], [1, 2]) == 1.0 and V.auroc([1, 2], [3, 4]) == 0.0 and V.auroc([2], [2]) == 0.5
    assert abs(V.auroc([1, 3], [2]) - 0.5) < 1e-12 and abs(V.auroc([2, 2, 3], [1, 2]) - (0.75 + 0.75 + 1.0) / 3) < 1e-12
    rng = np.random.default_rng(0)
    x, y = rng.normal(1, 1, 400), rng.normal(0, 1, 500)
    brute = np.mean([[1.0 if a > b else 0.5 if a == b else 0.0 for b in y] for a in x])
    assert abs(V.auroc(x, y) - brute) < 1e-12
    rows = []
    for u in (1, 2):
        for ph in (1, 2):
            rows.append(dict(cls="real", phone=ph, session=1, user=u, r=0.03, b3d=True))
            rows.append(dict(cls="print", phone=ph, session=1, user=u, r=0.002 if ph == 1 else 0.05, b3d=ph != 1))
            rows.append(dict(cls="print", phone=ph, session=1, user=u, r=0.03, b3d=True))
    p = V.paired(rows, "r")
    assert p["n_triples"] == 4 and abs(p["auc"] - (0.75 + 0.75 + 0.25 + 0.25) / 4) < 1e-12, p
    assert abs(p["d3d_print_minus_real"] - (-0.5 - 0.5 + 0 + 0) / 4) < 1e-12, p
    print("5 eval metrics (AUROC, paired AUROC, paired P(3D) difference): ok")


if __name__ == "__main__":
    test_crop(); test_mask(); test_s(); test_sheet(); test_eval_metrics()
    print("all tests passed")
