"""Unit tests for clip_motion.py (numpy + cv2, no GPU; run: python test_clip_motion.py).

1. A slide past a flat picture (frames = a real photo shifted by s * f) reads total = s and yaw = 0.
2. A pure yaw of 6 degrees (frames = the photo warped by K R_y K^-1) reads |yaw| = 6 degrees and slide = 0.
3. The selection rule: rotation = largest |yaw|; slides = nearest unused measured s to small / medium / large, in that order.
4. End to end on a written video file: first / last frame decoding and the measured s.
"""
import os, tempfile
import numpy as np
import cv2
import clip_motion as cm

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTO = os.path.join(HERE, "..", "..", "photos", "4682", "IMG_4730.jpg")


def base_image():
    im = cv2.imread(PHOTO)
    assert im is not None, PHOTO
    return cv2.resize(im, (2400, 1350), interpolation=cv2.INTER_AREA)


def view(big, H=None, dx=0.0):
    """1920 x 1080 view of the centre of big, after a homography (normalised to the view) or a horizontal content shift dx px."""
    K = np.array([[cm.F1920, 0, 960], [0, cm.F1920, 540], [0, 0, 1.0]])
    T = np.array([[1, 0, -240.0], [0, 1, -135.0], [0, 0, 1]])          # big -> view coordinates (centre crop)
    M = np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1.0]]) if H is None else K @ H @ np.linalg.inv(K)
    return cv2.warpPerspective(big, M @ T, (1920, 1080), flags=cv2.INTER_LINEAR)


def test_slide():
    big = base_image()
    for s in (0.03, 0.08, 0.13):
        m = cm.motion(view(big), view(big, dx=-s * cm.F1920))      # camera right -> content left
        assert abs(m["total"] - s) < 0.003 and abs(m["yaw"]) < 0.002, (s, m)


def test_yaw():
    big = base_image()
    th = np.radians(6.0)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    m = cm.motion(view(big), view(big, H=R))
    assert abs(abs(np.degrees(np.arctan(m["yaw"]))) - 6.0) < 0.3 and abs(m["slide"]) < 0.01, m


def test_select():
    clips = {"a": {"s": 0.036, "yaw_deg": 0.2}, "b": {"s": 0.076, "yaw_deg": -0.6}, "c": {"s": 0.089, "yaw_deg": 0.1},
             "d": {"s": 0.097, "yaw_deg": 12.9}, "e": {"s": 0.414, "yaw_deg": 3.5}}
    rot, picks, unused = cm.select_item(clips, [0.030, 0.040, 0.117])
    assert rot == "d" and [c for _, _, c in picks] == ["a", "b", "c"] and unused == ["e"], (rot, picks, unused)


def test_video():
    big = base_image()
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "clip.mp4")
        w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080))
        n = 20
        for k in range(n):
            w.write(view(big, dx=-0.08 * cm.F1920 * k / (n - 1)))
        w.release()
        f0, f1, nr = cm.first_last(p)
        m = cm.motion(f0, f1)
        assert nr == n and abs(m["total"] - 0.08) < 0.004, (nr, m)


if __name__ == "__main__":
    for t in (test_slide, test_yaw, test_select, test_video):
        t(); print(t.__name__, "ok")
    print("all passed")
