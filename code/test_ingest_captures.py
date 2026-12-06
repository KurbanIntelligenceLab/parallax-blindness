"""Unit tests for ingest_captures.py and a6_common.py (numpy + cv2 + ffmpeg, no GPU, no cluster; run: python test_ingest_captures.py).

1. File names: sweep / rot / hand / unlabelled, tokens in any order, scene names with underscores, case of the extension.
2. Frame times: 4 indices t = 0, T/3, 2T/3, T of n frames, always inside the clip, n >= 4 asserted.
3. Crops: centre square (landscape and portrait) lands on the right pixels and has size 518; the non-square copy has a long side
   of 518 and a multiple of 14 on the other side; the mask polygon lands in the cropped frame at the right place.
4. End to end on a synthetic clip written with ffmpeg: the extracted frames are the ones at the 4 indices (the 16 x 16 block in
   the top-left corner of frame k carries a brightness ramp), and a portrait clip with a 90 degree display-matrix tag comes out upright.
5. a6_common: plane_resid / central_mask equal analyze_all's (when scipy is available); relief of an exact plane is ~0 and of a
   bowl is positive; q equals the harness q for GT relief >= 0.02 and q_strict divides by the raw GT relief; rule_record reproduces
   rba_test_eval's frozen rule on synthetic fields (every branch: switch, keep_lr, keep_region, poor_fit, no_evidence).
"""
import json, os, subprocess, sys, tempfile
import numpy as np
import cv2
import ingest_captures as ic
import a6_common as c


def test_names():
    m = ic.parse_name("poster_d100_b8.mov")
    assert (m["scene"], m["kind"], m["d_cm"], m["b_cm"]) == ("poster", "sweep", 100.0, 8.0) and abs(m["s"] - 0.08) < 1e-12
    m = ic.parse_name("framed_picture_b16_d200.MOV")
    assert (m["scene"], m["kind"], m["d_cm"], m["b_cm"]) == ("framed_picture", "sweep", 200.0, 16.0) and abs(m["s"] - 0.08) < 1e-12
    m = ic.parse_name("desk_d50_rot.mov")
    assert (m["scene"], m["kind"], m["s"], m["b_cm"], m["d_cm"]) == ("desk", "rot", 0.0, 0.0, 50.0)
    m = ic.parse_name("desk_rot.mov")
    assert (m["scene"], m["kind"], m["s"], m["d_cm"]) == ("desk", "rot", 0.0, None)
    m = ic.parse_name("desk_d100_hand.mp4")
    assert (m["scene"], m["kind"], m["s"]) == ("desk", "hand", None)
    m = ic.parse_name("desk_d100_b4_hand.mp4")
    assert (m["kind"], m["s"]) == ("hand", 0.04)
    m = ic.parse_name("mural.mov")
    assert (m["scene"], m["kind"], m["s"]) == ("mural", "unlabelled", None)
    m = ic.parse_name("d100.mov")                      # a single token is the scene name, never a label
    assert m["scene"] == "d100"
    m = ic.parse_name("my poster (1)_d100_b8.mov")     # clip names become safe directory names
    assert m["clip"] == "my-poster--1-_d100_b8" and m["scene"] == "my poster (1)" and m["s"] == 0.08


def test_indices():
    assert ic.pick_indices(4) == [0, 1, 2, 3]
    assert ic.pick_indices(31) == [0, 10, 20, 30]
    for n in (4, 5, 17, 90, 91, 150, 3601):
        i = ic.pick_indices(n)
        assert i[0] == 0 and i[-1] == n - 1 and i == sorted(i) and len(set(i)) == 4, (n, i)
        assert abs(i[1] - (n - 1) / 3) <= 0.5 and abs(i[2] - 2 * (n - 1) / 3) <= 0.5
    try:
        ic.pick_indices(3)
        raise SystemExit("n = 3 must be refused")
    except AssertionError:
        pass


def test_crops():
    for (h, w) in [(1080, 1920), (1920, 1080), (480, 640), (2160, 3840)]:
        img = np.zeros((h, w, 3), np.uint8)
        s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2
        img[y0:y0 + s, x0:x0 + s] = 200                  # the central square is bright, the rest dark
        sq, box = ic.square_crop(img)
        assert sq.shape == (518, 518, 3) and box == (x0, y0, s) and sq.min() >= 199, (h, w)
        H, W = ic.ns_size(h, w)
        assert max(H, W) == 518 and min(H, W) % 14 == 0 and abs(min(H, W) / 518 - min(h, w) / max(h, w)) < 7 / 518 + 1e-9, (h, w, H, W)
        assert ic.nonsquare(img).shape[:2] == (H, W)
    # mask: a rectangle covering the left half of the central square, given as fractions of a 480 x 640 frame
    box = (80, 0, 480)
    m = ic.mask_from_corners([[80 / 640, 0], [320 / 640, 0], [320 / 640, 1], [80 / 640, 1]], (480, 640), "sq", box, (518, 518))
    assert m[:, :255].mean() > 0.97 and m[:, 263:].mean() < 0.03
    m = ic.mask_from_corners([[0, 0], [320, 0], [320, 480], [0, 480]], (480, 640), "ns", None, (392, 518))
    assert m[:, :255].mean() > 0.97 and m[:, 263:].mean() < 0.03


def write_clip(path, n, size=(160, 120), rotate=0):
    """n frames, frame k has brightness 20 * k in a 16 x 16 block at the top-left (lossy codec: compare with a tolerance)."""
    w, h = size
    with tempfile.TemporaryDirectory() as td:
        for k in range(n):
            im = np.full((h, w, 3), 90, np.uint8); im[:16, :16] = min(255, 20 * k) if n <= 12 else int(255 * k / (n - 1))
            cv2.imwrite(os.path.join(td, f"f{k:03d}.png"), im)
        cmd = ["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", os.path.join(td, "f%03d.png"), "-c:v", "libx264", "-crf", "10",
               "-pix_fmt", "yuv420p"]
        if rotate:
            cmd += ["-metadata:s:v", f"rotate={rotate}"]
        subprocess.run(cmd + [path], check=True)


def test_extract_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "x_d100_b8.mov")
        n = 31
        write_clip(p, n)
        fr, idx, info = ic.extract_frames(p)
        assert idx == [0, 10, 20, 30] and info["n"] == n and len(fr) == 4
        val = [int(f[2:10, 2:10].mean()) for f in fr]
        want = [int(255 * k / (n - 1)) for k in idx]
        assert all(abs(a - b) <= 4 for a, b in zip(val, want)), (val, want)       # the right frames, in order
        assert fr[0].shape[:2] == (120, 160)


def test_extract_rotation_tag():
    """A phone clip held in portrait carries a rotation tag (display matrix): the frames must come out upright (portrait)."""
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a.mov"); b = os.path.join(td, "b_d100_b8.mov")
        write_clip(a, 31, size=(160, 120))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", a, "-c", "copy", b], check=True)
        fr, idx, _ = ic.extract_frames(b)
        assert fr[0].shape[:2] == (160, 120) and idx == [0, 10, 20, 30]
        sq, box = ic.square_crop(fr[0])
        assert sq.shape == (518, 518, 3) and box == (0, 20, 120)
        assert ic.nonsquare(fr[0]).shape[:2] == (518, 392)


def test_common():
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    inv_plane = 0.5 + 0.004 * xx + 0.002 * yy
    r, _, n = c.relief(1.0 / inv_plane)
    assert r < 1e-9 and n > 1000
    inv_bowl = 1.0 + 0.2 * ((xx - 32) ** 2 + (yy - 32) ** 2) / 32 ** 2
    r2, rg, _ = c.relief(1.0 / inv_bowl, inv_bowl)
    assert r2 > 0.02 and abs(r2 - rg) < 1e-9
    # q: harness q for GT relief >= 0.02, floored below; q_strict divides by the raw GT relief
    assert c.q_reported(0.04, 0.08) == (0.5, 0.5)
    assert c.q_reported(0.04, 0.004) == (2.0, 10.0)
    assert not (c.q_reported(0.009, 0.003)[0] > 0.5) and c.q_reported(0.009, 0.003)[1] > 0.5
    try:
        import analyze_all as aa
        rng = np.random.default_rng(0)
        inv = rng.uniform(0.5, 2.0, (40, 50)); m = aa.central_mask(40, 50) & (rng.uniform(size=(40, 50)) > 0.1)
        assert abs(aa.plane_resid(inv, m) - c.plane_resid(inv, m)) < 1e-12 and (aa.central_mask(40, 50) == c.central_mask(40, 50)).all()
    except ImportError:
        print("  (scipy missing: analyze_all comparison skipped)")

    def z(gate=1, lr0=9000., lrm=10., regions=((0.0, 500),) * 9, rot=2.0, fit=0.5, evid=1):
        return {"rba_hyp": np.array([0, 0, 0, 0, 0.3, lr0, lrm, 100], np.float32), "rba_regions": np.array(regions, np.float32),
                "rba_gate": np.int8(gate), "rba_info": np.array([[1, rot, fit, float(evid)]], np.float32)}
    assert c.rule_record(z())["outcome"] == "switch" and c.rule_record(z())["switch"]
    assert c.rule_record(z(lr0=4000.))["outcome"] == "keep_lr"
    assert c.rule_record(z(lr0=9000., lrm=12000.))["outcome"] == "keep_lr"                    # flipped fit explains it better
    assert c.rule_record(z(regions=((0.0, 500),) * 8 + ((0.9, 500),)))["outcome"] == "keep_region"
    assert c.rule_record(z(regions=((0.0, 500),) * 8 + ((0.9, 50),)))["outcome"] == "switch"  # a region with < 100 points does not count
    assert c.rule_record(z(regions=((0.0, 50),) * 9))["outcome"] == "keep_region"             # no populated region: no switch
    assert c.rule_record(z(gate=0, evid=1))["outcome"] == "poor_fit"
    assert c.rule_record(z(gate=0, evid=0))["outcome"] == "no_evidence"
    assert c.rule_record({"depth_z": 0})["outcome"] == "single_frame" and c.rule_record(None)["outcome"] == "missing"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("all passed")
