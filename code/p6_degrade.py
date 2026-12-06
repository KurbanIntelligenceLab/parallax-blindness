"""P6: synthetic per-frame degradations for the standard suites ("a few frames of my handheld capture are bad").

Two types, applied in linear light (sRGB -> linear -> degrade -> sRGB, 8-bit):
  blur   linear motion blur: a line kernel of length L px (anti-aliased by 4x supersampling) at a random angle.
         L is given on the model-input scale (518 px over the long side) and scaled to the image's own long side.
  dark   low light: linear intensity divided by f, then Poisson-Gaussian sensor noise (gain g electrons at full scale,
         read noise sigma_r), no re-brightening (RealX3D low-light JPEGs stay dark: mean grey 0.02-0.05 at 518 px).
Parameters are drawn per frame from a seeded generator (see draw_params), so every model sees the same images.
Usage (unit tests): p6_degrade.py --test
"""
import argparse
import numpy as np
import cv2

LONG = 518.0


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def line_kernel(L, angle_deg, ss=4):
    """Normalised line kernel of length L px (odd square support), anti-aliased by ss x supersampling."""
    n = int(np.ceil(L)) // 2 * 2 + 3
    big = np.zeros((n * ss, n * ss), np.float32)
    c = (n * ss - 1) / 2.0
    dx, dy = np.cos(np.radians(angle_deg)) * L * ss / 2, np.sin(np.radians(angle_deg)) * L * ss / 2
    sh = 4                                                       # cv2 sub-pixel coordinates (1/16 px)
    pt = lambda x, y: (int(round(x * 2 ** sh)), int(round(y * 2 ** sh)))
    cv2.line(big, pt(c - dx, c - dy), pt(c + dx, c + dy), 1.0, thickness=ss, lineType=cv2.LINE_AA, shift=sh)
    k = cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def motion_blur(img, L_model, angle_deg):
    """img uint8 [H,W,3]; L_model = blur length on the 518-px model scale."""
    L = L_model * max(img.shape[:2]) / LONG
    k = line_kernel(L, angle_deg)
    lin = srgb_to_lin(img.astype(np.float32) / 255.0)
    out = cv2.filter2D(lin, -1, k, borderType=cv2.BORDER_REFLECT)
    return (lin_to_srgb(out) * 255.0 + 0.5).astype(np.uint8)


def low_light(img, f, rng, gain=4000.0, read=0.002):
    """Divide linear intensity by f, add shot noise (gain e- at full scale) and Gaussian read noise."""
    lin = srgb_to_lin(img.astype(np.float32) / 255.0) / f
    lin = rng.poisson(lin * gain).astype(np.float32) / gain + rng.normal(0, read, lin.shape).astype(np.float32)
    return (lin_to_srgb(lin) * 255.0 + 0.5).astype(np.uint8)


def draw_params(kind, rng):
    if kind == "blur":
        return {"L": float(rng.uniform(10, 24)), "angle": float(rng.uniform(0, 180))}
    if kind == "dark":
        return {"f": float(rng.uniform(10, 25))}
    raise ValueError(kind)


def apply(img, kind, p, rng):
    if kind == "blur":
        return motion_blur(img, p["L"], p["angle"])
    return low_light(img, p["f"], rng)


def resize_long(img, long=1024):
    h, w = img.shape[:2]
    s = long / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- tests

def _lapvar(img):
    g = cv2.cvtColor(cv2.resize(img, (518, round(img.shape[0] * 518 / img.shape[1])), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float64) / 255
    return cv2.Laplacian(g, cv2.CV_64F).var()


def test():
    rng = np.random.default_rng(0)
    # kernel: normalised, length grows with L, symmetric under 180 deg
    for L in (3.0, 10.0, 40.0):
        k = line_kernel(L, 30)
        assert abs(k.sum() - 1) < 1e-5 and k.min() >= 0
        assert np.abs(k - line_kernel(L, 210)).sum() < 0.1                 # same line up to endpoint rounding
    k = line_kernel(20, 0)
    assert (k.sum(0) > 1e-4).sum() >= 19 and (k.sum(1) > 1e-4).sum() <= 4, "horizontal kernel is a horizontal line"
    # constant image unchanged by blur; texture loses sharpness monotonically with L
    const = np.full((300, 400, 3), 120, np.uint8)
    assert np.abs(motion_blur(const, 15, 45).astype(int) - 120).max() <= 1
    tex = (rng.uniform(0, 255, (600, 800, 3))).astype(np.uint8)
    tex = cv2.GaussianBlur(tex, (0, 0), 2)
    lv = [_lapvar(motion_blur(tex, L, 20)) for L in (0.5, 5, 15, 30)]
    assert all(a > b for a, b in zip(lv, lv[1:])), lv
    # length scales with resolution: same model-scale blur on a 2x image gives about the same sharpness ratio
    tex2 = cv2.resize(tex, (1600, 1200), interpolation=cv2.INTER_CUBIC)
    r1 = _lapvar(motion_blur(tex, 15, 20)) / _lapvar(tex); r2 = _lapvar(motion_blur(tex2, 15, 20)) / _lapvar(tex2)
    assert 0.5 < r1 / r2 < 2.0, (r1, r2)
    # low light: mean linear intensity / f, noise present, deterministic for a seed
    mid = np.full((200, 200, 3), 180, np.uint8)
    d = low_light(mid, 10.0, np.random.default_rng(1))
    lin_in, lin_out = srgb_to_lin(180 / 255.0), srgb_to_lin(d.astype(np.float64) / 255).mean()
    assert abs(lin_out / lin_in - 0.1) < 0.01, lin_out / lin_in
    assert d.std() > 0.5
    assert np.array_equal(d, low_light(mid, 10.0, np.random.default_rng(1)))
    # srgb round trip
    x = np.linspace(0, 1, 101)
    assert np.allclose(lin_to_srgb(srgb_to_lin(x)), x, atol=1e-6)
    print("p6_degrade tests OK", [round(v, 5) for v in lv], round(r1, 3), round(r2, 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    if ap.parse_args().test:
        test()
