"""F2: dot-defined dome vs depth-reversed bowl (kinetic depth / depth reversal).

Class "dome": a convex half-ellipsoid relief (bulging toward the camera) rotating by +rot degrees
about a vertical axis through its base centre. Class "bowl": the depth-reversed relief rotating by
-rot. Under orthographic projection the two classes give identical images; perspective (larger FoV)
breaks the tie. The object always spans `obj_frac` of the image width, so the FoV alone sets the
strength of perspective.

The camera is fixed (identity extrinsics); the object moves. Equivalently the camera orbits a
static object; ground-truth camera poses for that view are written to the metadata.

Render modes:
  dots    - Gaussian blobs on a uniform grey background
  sprites - each dot is a small screen-aligned random-texture patch (same patch in every frame);
            it adds matchable texture but no shape cue (no foreshortening, no shading)
"""
import argparse, json, os
import numpy as np
from scipy.spatial.transform import Rotation as Rot

W = H = 518


def make_points(n, R, h, rng):
    rho = R * np.sqrt(rng.uniform(0, 1, n))           # uniform in the disk: equal image density
    phi = rng.uniform(0, 2 * np.pi, n)
    x, y = rho * np.cos(phi), rho * np.sin(phi)
    relief = h * np.sqrt(np.clip(1 - (rho / R) ** 2, 0, 1))
    return x, y, relief


def generate(fov, rot, cls, n_dots=100, n_frames=4, hfrac=0.5, obj_frac=0.5, jitter=1.0,
             mode="dots", dot_sigma=1.2, sprite=9, seed=0):
    rng = np.random.default_rng(seed)
    f = (W / 2) / np.tan(np.radians(fov) / 2)
    Z0 = 10.0
    R = obj_frac * (W / 2) / f * Z0
    h = hfrac * R
    x, y, relief = make_points(n_dots, R, h, rng)
    sgn = 1.0 if cls == "dome" else -1.0
    z_rel = -sgn * relief                              # dome: toward camera (smaller z)
    P = np.c_[x, y, z_rel]
    c = np.array([0.0, 0.0, Z0])
    angs = np.radians(np.linspace(0, rot, n_frames)) * sgn   # bowl rotates the other way
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])

    sprites = rng.uniform(0.15, 0.95, size=(n_dots, sprite, sprite)) if mode == "sprites" else None
    frames, uv_all, cams = [], [], []
    for k, a in enumerate(angs):
        Rk = Rot.from_rotvec([0, a, 0]).as_matrix()
        Pk = P @ Rk.T + c
        uv = (K @ (Pk / Pk[:, 2:3]).T).T[:, :2]
        uv = uv + rng.normal(0, jitter, uv.shape)       # i.i.d. dot-position noise in every frame
        uv_all.append(uv)
        # equivalent camera-orbit pose (world = object frame at frame 0): camera k sees R_k P + c
        cams.append({"R_cw": Rk.tolist(), "t_cw": (c - Rk @ c).tolist()})
        img = np.full((H, W), 0.5, np.float32)
        order = np.argsort(-Pk[:, 2])                   # far first, near last
        if mode == "dots":
            yy, xx = np.mgrid[0:H, 0:W]
            acc = np.zeros((H, W), np.float32)
            for i in order:
                u, v = uv[i]
                x0, x1 = int(max(u - 5, 0)), int(min(u + 6, W))
                y0, y1 = int(max(v - 5, 0)), int(min(v + 6, H))
                if x1 <= x0 or y1 <= y0:
                    continue
                g = np.exp(-((xx[y0:y1, x0:x1] - u) ** 2 + (yy[y0:y1, x0:x1] - v) ** 2) / (2 * dot_sigma ** 2))
                acc[y0:y1, x0:x1] = np.maximum(acc[y0:y1, x0:x1], g)
            img = img + 0.5 * acc
        else:
            r = sprite // 2
            for i in order:
                u, v = np.round(uv[i]).astype(int)
                if r <= u < W - r and r <= v < H - r:
                    img[v - r:v + r + 1, u - r:u + r + 1] = sprites[i]
        frames.append(np.clip(img, 0, 1))
    meta = {
        "family": "F2", "cls": cls, "fov": fov, "rot": rot, "n_dots": n_dots, "n_frames": n_frames,
        "hfrac": hfrac, "obj_frac": obj_frac, "jitter": jitter, "mode": mode, "seed": seed,
        "K": K.tolist(), "Z0": Z0, "R": R, "h": h,
        "points_obj": P.tolist(),
        "relief_dome_ref": (-relief).tolist(),          # dome-relief z (toward camera negative), frame 0
        "uv": [u.tolist() for u in uv_all], "cams": cams,
    }
    return frames, meta


def save(frames, meta, out_dir):
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    for k, fr in enumerate(frames):
        cv2.imwrite(os.path.join(out_dir, f"{k:02d}.png"), (np.repeat(fr[..., None], 3, 2) * 255).round().astype(np.uint8))
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fov", type=float, default=60)
    ap.add_argument("--rot", type=float, default=6)
    ap.add_argument("--cls", default="dome", choices=["dome", "bowl"])
    ap.add_argument("--mode", default="dots", choices=["dots", "sprites"])
    ap.add_argument("--n_dots", type=int, default=100)
    ap.add_argument("--n_frames", type=int, default=4)
    ap.add_argument("--jitter", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    fr, m = generate(a.fov, a.rot, a.cls, a.n_dots, a.n_frames, jitter=a.jitter, mode=a.mode, seed=a.seed)
    save(fr, m, a.out)
