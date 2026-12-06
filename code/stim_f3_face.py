"""F3: convex face vs hollow (depth-inverted) mask, seen by a translating camera.

The face mesh is centred and turned to look at the camera (camera at the origin looking along +z).
class "convex": the face as is.
class "hollow": depth reflected about the plane z = z_rim (the mask's back plane), i.e. the inside
                of the mask seen from the front. Its light is mirrored (-Lx, -Ly, Lz), so that under
                orthographic projection the Lambertian shading of the two classes is identical
                (the classical hollow-face metamer). Perspective and parallax break the tie.
A textured backdrop plane behind the face is shared by both classes (camera-motion cue).
s = baseline / face distance. Frame 0 is the reference camera.
"""
import json, os
import numpy as np
from stim_f1_print import Renderer, euler, RES


def load_mesh(path, n_face_verts=9409, n_face_polys=9230):
    """ICT FaceKit generic_neutral_mesh.obj: the 'full face area' is vertices [0:9408] and polygons
    [0:9229] (README table). Polygons are fan-triangulated. Model axes: y up, face toward +z."""
    verts, polys = [], []
    for line in open(path):
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            polys.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    v = np.asarray(verts[:n_face_verts], np.float64)
    tris = []
    for p in polys[:n_face_polys]:
        if max(p) >= n_face_verts:
            continue
        tris += [[p[0], p[i], p[i + 1]] for i in range(1, len(p) - 1)]
    f = np.asarray(tris, np.int32)
    v[:, 1] *= -1; v[:, 2] *= -1          # rotate 180 deg about x: y down (OpenCV), nose toward camera
    return v, f


def vertex_normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(3):
        np.add.at(n, f[:, i], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def prepare_face(v, f, fov_deg=40.0, width_frac=0.45, dist=1.0):
    """Centre the (already camera-facing) face mask, scale it to width_frac of the image and put
    its rim plane at distance `dist`."""
    v = v - v.mean(0)
    f_px = (RES / 2) / np.tan(np.radians(fov_deg) / 2)
    target_w = width_frac * RES / f_px * dist
    v = v * (target_w / (v[:, 0].max() - v[:, 0].min()))
    z_rim = v[:, 2].max()
    v[:, 2] += dist - z_rim                               # rim plane at the face distance
    return v, f, dist


def vertex_texture(v, seed=7):
    """Smooth procedural albedo attached to vertex indices (computed on the convex face), so the
    hollow version carries the same colour at the same image position."""
    rng = np.random.default_rng(seed)
    x, y = v[:, 0] / np.ptp(v[:, 0]), v[:, 1] / np.ptp(v[:, 1])
    t = np.zeros(len(v))
    for _ in range(12):
        fx, fy = rng.uniform(2, 14, 2) * rng.choice([-1, 1], 2); ph = rng.uniform(0, 2 * np.pi)
        t += np.sin(2 * np.pi * (fx * x + fy * y) + ph)
    return np.clip(0.5 + 0.12 * t, 0.05, 0.95)


def make_face_sequence(renderer, v, f, s, cls, light, dist=1.0, fov_deg=40.0, n_frames=4,
                       rot_deg=1.0, albedo=0.7, ambient=0.15, noise=2 / 255, seed=0, backdrop=True,
                       texture_only=False):
    rng = np.random.default_rng(seed)
    v = v.copy(); f = f.copy(); L = np.asarray(light, float) / np.linalg.norm(light)
    tex = vertex_texture(v) if texture_only else None
    if cls == "hollow":
        # depth reversal along each camera ray about the mid-depth plane z_c: every vertex keeps its
        # reference-image position (same silhouette, same projection), only its depth is mirrored
        z_c = 0.5 * (v[:, 2].min() + v[:, 2].max())
        v = v * ((2 * z_c - v[:, 2]) / v[:, 2])[:, None]
        L = np.array([-L[0], -L[1], L[2]])
    n = vertex_normals(v, f)
    n *= np.sign(np.sum(n * (-v), axis=1, keepdims=True) + 1e-12)   # orient normals toward the camera
    shade = tex if texture_only else np.clip(ambient + albedo * np.clip(n @ (-L), 0, None), 0, 1)
    col = np.repeat(shade[:, None], 3, 1).astype(np.float32)
    verts, cols, faces = v, col, f
    if backdrop:
        brng = np.random.default_rng(12345)              # same backdrop for every trial
        g = 64; zb = 2.0 * dist; half = 1.2 * dist * np.tan(np.radians(fov_deg))
        ys, xs = np.mgrid[-half:half:g * 1j, -half:half:g * 1j]
        bv = np.c_[xs.ravel(), ys.ravel(), np.full(g * g, zb)]
        tex = brng.uniform(0.25, 0.75, (g, g)); tex = np.kron(tex[::4, ::4], np.ones((4, 4)))[:g, :g]
        bc = np.repeat(tex.reshape(-1, 1), 3, 1).astype(np.float32)
        idx = np.arange(g * g).reshape(g, g)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
        bf = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
        faces = np.concatenate([faces, bf + len(verts)]); verts = np.concatenate([verts, bv]); cols = np.concatenate([cols, bc])
    f_px = (RES / 2) / np.tan(np.radians(fov_deg) / 2)
    K = np.array([[f_px, 0, RES / 2], [0, f_px, RES / 2], [0, 0, 1.0]])
    phi = rng.uniform(-0.3, 0.3); direction = np.array([np.cos(phi), np.sin(phi), 0.0])
    sign = rng.choice([-1, 1])
    cams = []
    for k in range(n_frames):
        if k == 0:
            R, C = np.eye(3), np.zeros(3)
        else:
            R = euler(np.radians(rng.uniform(-rot_deg, rot_deg)), np.radians(rng.uniform(-rot_deg, rot_deg)))
            C = sign * s * dist * (k / (n_frames - 1)) * direction
        cams.append((R, -R @ C))
    nrng = np.random.default_rng(seed + 4242)
    frames, depths, clean = [], [], []
    for k, (R, t) in enumerate(cams):
        c, dmap, _ = renderer.render(verts.astype(np.float32), cols, faces.astype(np.int32), K, R.astype(np.float32), t.astype(np.float32))
        clean.append(c)
        frames.append(np.clip(np.round((c + nrng.normal(0, noise, c.shape)) * 255), 0, 255).astype(np.uint8))
        depths.append(dmap.astype(np.float16))
    meta = {"family": "F3", "cls": cls, "s": s, "dist": dist, "fov": fov_deg, "K": K.tolist(),
            "light": L.tolist(), "cams": [{"R_cw": R.tolist(), "t_cw": t.tolist()} for R, t in cams],
            "noise": noise, "seed": seed, "backdrop": backdrop, "texture_only": texture_only}
    return frames, depths, clean, meta


if __name__ == "__main__":
    import argparse, cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--levels", default="0,0.005,0.01,0.02,0.04,0.08,0.16")
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--texture_only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = Renderer()
    v0, f0 = load_mesh(a.mesh)
    v, f, dist = prepare_face(v0, f0)
    if a.test:
        rows, res = [], {}
        L = [0.3, 0.6, 1.0]
        for s in [0.0, 0.08]:
            outs = {}
            for cls in ["convex", "hollow"]:
                fr, dp, cl, meta = make_face_sequence(r, v, f, s, cls, L, noise=0.0, seed=3, texture_only=a.texture_only)
                outs[cls] = cl
                rows.append(np.concatenate([(c * 255).astype(np.uint8) for c in cl], 1))
            res[f"s{s}_frame0_meanabs_convex_vs_hollow"] = float(np.abs(outs["convex"][0] - outs["hollow"][0]).mean())
            res[f"s{s}_dprime_ske_sigma_2_255"] = float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(outs["convex"], outs["hollow"]))) / (2 / 255))
        cv2.imwrite(os.path.join(a.out, "f3_test_sheet.png"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
        print(json.dumps(res, indent=1))
    else:
        levels = [float(x) for x in a.levels.split(",")]
        lst, io = [], {}
        rng = np.random.default_rng(0)
        for s in levels:
            for seed in range(a.seeds):
                el = rng.uniform(np.radians(20), np.radians(60)); az = rng.uniform(-np.pi / 3, np.pi / 3)
                L = [np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)]   # light from above-front
                clean = {}
                for cls in ["convex", "hollow"]:
                    fr, dp, cl, meta = make_face_sequence(r, v, f, s, cls, L, seed=seed + 31, texture_only=a.texture_only)
                    d = os.path.join(a.out, f"s{s:.4f}", cls, f"r{seed:03d}")
                    os.makedirs(d, exist_ok=True)
                    for k, im in enumerate(fr):
                        cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                    np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=np.stack(dp))
                    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
                    lst.append(d); clean[cls] = cl
                io.setdefault(f"{s:.4f}", []).append(float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(clean["convex"], clean["hollow"]))) / meta["noise"]))
        open(os.path.join(a.out, "list_f3.txt"), "w").write("\n".join(lst) + "\n")
        json.dump({k: {"dprime_ske_mean": float(np.mean(x)), "n": len(x)} for k, x in io.items()},
                  open(os.path.join(a.out, "ideal_observer_f3.json"), "w"), indent=1)
