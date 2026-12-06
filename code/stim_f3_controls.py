"""F3 controls (T5b): inverted face, non-face object with the same texture, several ICT identities.

Every condition reuses the pilot F3 construction (stim_f3_face.py): object centred on the optical
axis, rim plane (largest z) at distance 1, FoV 40 deg, shared textured backdrop at distance 2,
camera translating by s * dist with small random rotations. Class "hollow" = every vertex's depth
mirrored along its own camera ray about the mid-depth plane (same reference-image position, same
silhouette), light mirrored (-Lx, -Ly, Lz). Texture-only (main condition): per-vertex procedural
albedo (stim_f3_face.vertex_texture, seed 7), no shading. Shaded (secondary): Lambert + ambient.

make_object_sequence() is make_face_sequence() with the albedo passed in explicitly, so that it can
stay attached to the vertices when the object is rotated; with albedo = vertex_texture(v) it
reproduces the pilot bit for bit (unit test).

Conditions
  upright : the pilot face (generic neutral ICT mesh), regression target.
  inverted: the same prepared face rotated 180 deg about the optical axis, (x, y, z) -> (-x, -y, z).
            The albedo is computed on the upright face and stays on its vertices, so texture-only
            frame 0 = upright frame 0 rotated 180 deg (backdrop excepted). The light stays in the
            camera frame (from above-front in the image, same samples as upright): the shading cue
            is unchanged and only the face orientation differs (Hill & Bruce 1993 design).
  nonface : a smooth convex elliptical cap z = z_rim - h (1 - rho^q), rho = elliptical radius. Its
            rim ellipse matches the face's frame-0 image bbox (width, height, centre), h = the face's
            peak relief (rim to nose tip) and q (>= 2; q = 2 is the elliptic paraboloid) is set by
            bisection so that the mean relief over the rendered silhouette equals the face's
            (rendered frame-0 depth). q is capped below 1 / h so that the image radius stays
            monotonic in rho (no self-occlusion; the face itself has some). Same texture generator
            on its own vertices.
  idNN    : ICT FaceKit identity = neutral + sum_i w_i (identity_i - neutral) on the full face area
            (vertices 0..9408, polygons 0..9229), w ~ N(0, 1)^100 from numpy default_rng(1000 + NN)
            (the distribution of the official FaceModel.randomize_identity), then prepare_face
            (same image width as the pilot face).
"""
import json, os
import numpy as np
from stim_f1_print import Renderer, euler, RES
from stim_f3_face import load_mesh, vertex_normals, prepare_face, vertex_texture

N_FACE_VERTS = 9409


# ----------------------------------------------------------------------------- geometry

def read_obj_vertices(path, n=N_FACE_VERTS):
    vs = []
    for line in open(path):
        if line.startswith("v "):
            vs.append([float(x) for x in line.split()[1:4]])
            if len(vs) == n:
                break
    return np.asarray(vs, np.float64)


def identity_coeffs(nn, n_modes=100):
    return np.random.default_rng(1000 + nn).normal(size=n_modes)


def identity_mesh(model_dir, coeffs):
    """Face-area mesh of one ICT identity, in the pilot's camera-facing axes (y down, nose to camera)."""
    v0, f = load_mesh(os.path.join(model_dir, "generic_neutral_mesh.obj"))   # flipped axes
    v = v0.copy()
    for i, w in enumerate(coeffs):
        if w == 0:
            continue
        d = read_obj_vertices(os.path.join(model_dir, f"identity{i:03d}.obj"))
        d[:, 1] *= -1; d[:, 2] *= -1                                       # same flip as load_mesh
        v += w * (d - v0)
    return v, f


def rotate_inplane(v, deg=180.0):
    """Rotate about the optical axis (the prepared face is centred on it)."""
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    return v @ R.T


def cap_mesh(A, B, h, q, z_rim=1.0, cx=0.0, cy=0.0, nr=64, nt=256):
    """Elliptical cap height field over the rim plane: (x, y) = (cx + rho A cos t, cy + rho B sin t),
    z = z_rim - h (1 - rho^q). Polar grid, consistent winding."""
    rho = np.linspace(0, 1, nr + 1)[1:]
    t = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    R_, T_ = np.meshgrid(rho, t, indexing="ij")                     # [nr, nt]
    x = cx + R_ * A * np.cos(T_); y = cy + R_ * B * np.sin(T_)
    z = z_rim - h * (1 - R_ ** q)
    v = np.r_[[[cx, cy, z_rim - h]], np.c_[x.ravel(), y.ravel(), z.ravel()]]
    idx = 1 + np.arange(nr * nt).reshape(nr, nt)
    nxt = np.roll(idx, -1, axis=1)
    fan = np.stack([np.zeros(nt, int), idx[0], nxt[0]], -1)
    a, b, c, d = idx[:-1], nxt[:-1], idx[1:], nxt[1:]
    quads = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    return v, np.concatenate([fan, quads]).astype(np.int32)


def f_px(fov_deg=40.0):
    return (RES / 2) / np.tan(np.radians(fov_deg) / 2)


def frame0_depth(renderer, v, f, fov_deg=40.0):
    K = np.array([[f_px(fov_deg), 0, RES / 2], [0, f_px(fov_deg), RES / 2], [0, 0, 1.0]])
    col = np.full((len(v), 3), 0.5, np.float32)
    _, d, _ = renderer.render(v.astype(np.float32), col, f.astype(np.int32), K, np.eye(3, dtype=np.float32), np.zeros(3, np.float32))
    return d


def object_stats(depth, dist=1.0):
    """Image extents and relief of an object from its frame-0 depth (backdrop excluded)."""
    m = (depth > 0) & (depth < 1.5 * dist)
    ys, xs = np.nonzero(m)
    return {"area_px": int(m.sum()), "width_px": int(xs.max() - xs.min() + 1), "height_px": int(ys.max() - ys.min() + 1),
            "centre_px": [float((xs.max() + xs.min() + 1) / 2), float((ys.max() + ys.min() + 1) / 2)],
            "peak_relief": float(dist - depth[m].min()), "mean_relief": float(np.mean(dist - depth[m]))}


def make_nonface(renderer, v_face, f_face, dist=1.0, fov_deg=40.0):
    """Cap matched to the prepared face: rim ellipse = the face's frame-0 image bbox, peak relief =
    the face's, mean relief over the silhouette = the face's (bisection on q in [2, 0.95 / h])."""
    st = object_stats(frame0_depth(renderer, v_face, f_face, fov_deg), dist)
    fp = f_px(fov_deg)
    A = st["width_px"] / 2 / fp * dist; B = st["height_px"] / 2 / fp * dist
    cx = (st["centre_px"][0] - RES / 2) / fp * dist; cy = (st["centre_px"][1] - RES / 2) / fp * dist
    h = st["peak_relief"]
    lo, hi = 2.0, 0.95 * dist / h                                        # h q < z_rim: monotonic image radius
    for _ in range(30):
        q = 0.5 * (lo + hi)
        vc, fc = cap_mesh(A, B, h, q, dist, cx, cy)
        mr = object_stats(frame0_depth(renderer, vc, fc, fov_deg), dist)["mean_relief"]
        lo, hi = (lo, q) if mr > st["mean_relief"] else (q, hi)              # larger q -> fuller cap
    vc, fc = cap_mesh(A, B, h, q, dist, cx, cy)
    params = {"A": A, "B": B, "cx": cx, "cy": cy, "h": h, "q": q, "q_max": 0.95 * dist / h, "z_rim": dist, "face_stats": st,
              "cap_stats": object_stats(frame0_depth(renderer, vc, fc, fov_deg), dist)}
    return vc, fc, params


def build_condition(cond, renderer, mesh, model_dir=None, dist=1.0):
    """-> (v, f, albedo, info): prepared vertices, faces, per-vertex texture albedo, metadata."""
    v0, f0 = load_mesh(mesh)
    vu, fu, _ = prepare_face(v0, f0)
    if cond == "upright":
        return vu, fu, vertex_texture(vu), {}
    if cond == "inverted":
        return rotate_inplane(vu, 180.0), fu, vertex_texture(vu), {"inplane_rot_deg": 180.0}
    if cond == "nonface":
        vc, fc, params = make_nonface(renderer, vu, fu, dist)
        return vc, fc, vertex_texture(vc), {"cap": params}
    if cond.startswith("id"):
        nn = int(cond[2:])
        w = identity_coeffs(nn)
        vi, fi = identity_mesh(model_dir, w)
        vi, fi, _ = prepare_face(vi, fi)
        return vi, fi, vertex_texture(vi), {"identity_seed": 1000 + nn, "identity_coeffs": w.tolist()}
    raise ValueError(cond)


# ----------------------------------------------------------------------------- rendering

def make_object_sequence(renderer, v, f, s, cls, light, albedo=None, dist=1.0, fov_deg=40.0, n_frames=4,
                         rot_deg=1.0, ambient=0.15, lambert=0.7, noise=2 / 255, seed=0, backdrop=True,
                         texture_only=False):
    """stim_f3_face.make_face_sequence with an explicit per-vertex albedo for texture_only (the pilot
    computes vertex_texture(v) inside; passing that reproduces it exactly)."""
    rng = np.random.default_rng(seed)
    v = v.copy(); f = f.copy(); L = np.asarray(light, float) / np.linalg.norm(light)
    tex = (vertex_texture(v) if albedo is None else np.asarray(albedo, np.float64)) if texture_only else None
    if cls == "hollow":
        z_c = 0.5 * (v[:, 2].min() + v[:, 2].max())
        v = v * ((2 * z_c - v[:, 2]) / v[:, 2])[:, None]
        L = np.array([-L[0], -L[1], L[2]])
    n = vertex_normals(v, f)
    n *= np.sign(np.sum(n * (-v), axis=1, keepdims=True) + 1e-12)
    shade = tex if texture_only else np.clip(ambient + lambert * np.clip(n @ (-L), 0, None), 0, 1)
    col = np.repeat(shade[:, None], 3, 1).astype(np.float32)
    verts, cols, faces = v, col, f
    if backdrop:
        brng = np.random.default_rng(12345)
        g = 64; zb = 2.0 * dist; half = 1.2 * dist * np.tan(np.radians(fov_deg))
        ys, xs = np.mgrid[-half:half:g * 1j, -half:half:g * 1j]
        bv = np.c_[xs.ravel(), ys.ravel(), np.full(g * g, zb)]
        btex = brng.uniform(0.25, 0.75, (g, g)); btex = np.kron(btex[::4, ::4], np.ones((4, 4)))[:g, :g]
        bc = np.repeat(btex.reshape(-1, 1), 3, 1).astype(np.float32)
        idx = np.arange(g * g).reshape(g, g)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
        bf = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
        faces = np.concatenate([faces, bf + len(verts)]); verts = np.concatenate([verts, bv]); cols = np.concatenate([cols, bc])
    fpx = f_px(fov_deg)
    K = np.array([[fpx, 0, RES / 2], [0, fpx, RES / 2], [0, 0, 1.0]])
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


def pilot_lights(levels, n_seeds):
    """The pilot's light stream: rng(0), one (elevation, azimuth) draw per (s, seed) in loop order."""
    rng = np.random.default_rng(0); out = {}
    for s in levels:
        for seed in range(n_seeds):
            el = rng.uniform(np.radians(20), np.radians(60)); az = rng.uniform(-np.pi / 3, np.pi / 3)
            out[(s, seed)] = [np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)]
    return out


# ----------------------------------------------------------------------------- unit tests

def unit_tests(renderer, mesh, model_dir, out, conds):
    """(1) regression: upright via make_object_sequence == pilot make_face_sequence (tex + shaded);
    (2) per condition and mode: frame-0 convex-vs-hollow residual (whole image and object pixels),
        silhouette XOR between classes, image size, s = 0 residual over all frames and SKE d';
    (3) inverted texture-only frame 0 == upright frame 0 rotated 180 deg on object pixels;
    (4) sanity sheets (s = 0.08 sequences, frame-0 overview, depth maps)."""
    import cv2
    from stim_f3_face import make_face_sequence
    res = {"regression": {}, "conds": {}}
    L = [0.3, 0.6, 1.0]
    v0, f0 = load_mesh(mesh); vu, fu, _ = prepare_face(v0, f0)
    for tex in [True, False]:
        for s in [0.0, 0.08]:
            for cls in ["convex", "hollow"]:
                a = make_face_sequence(renderer, vu, fu, s, cls, L, seed=5, texture_only=tex)
                b = make_object_sequence(renderer, vu, fu, s, cls, L, albedo=vertex_texture(vu), seed=5, texture_only=tex)
                key = f"{'tex' if tex else 'shd'}_s{s}_{cls}"
                res["regression"][key] = {"png_max_absdiff": int(max(np.abs(x.astype(int) - y.astype(int)).max() for x, y in zip(a[0], b[0]))),
                                          "depth_max_absdiff": float(max(np.abs(x.astype(np.float32) - y.astype(np.float32)).max() for x, y in zip(a[1], b[1]))),
                                          "meta_equal": a[3] == b[3]}
    overview = {"tex": [], "shd": [], "depth": []}
    built = {}
    for cond in conds:
        v, f, alb, info = build_condition(cond, renderer, mesh, model_dir)
        built[cond] = (v, f, alb)
        if "cap" in info:
            res["nonface_params"] = info["cap"]
        if "identity_coeffs" in info:
            w = np.asarray(info["identity_coeffs"])
            info = {"identity_seed": info["identity_seed"], "coeff_norm": float(np.linalg.norm(w)), "coeff_absmax": float(np.abs(w).max())}
        r = {"info": info, "n_verts": int(len(v)), "n_tris": int(len(f))}
        for mode, tex in [("tex", True), ("shd", False)]:
            seqs = {}
            for s in [0.0, 0.08]:
                for cls in ["convex", "hollow"]:
                    seqs[(s, cls)] = make_object_sequence(renderer, v, f, s, cls, L, albedo=alb, noise=0.0, seed=3, texture_only=tex)
            cvx0, hol0 = seqs[(0.0, "convex")][2][0], seqs[(0.0, "hollow")][2][0]
            d_c = seqs[(0.0, "convex")][1][0].astype(np.float32); d_h = seqs[(0.0, "hollow")][1][0].astype(np.float32)
            m_c = (d_c > 0) & (d_c < 1.5); m_h = (d_h > 0) & (d_h < 1.5)
            diff = np.abs(cvx0 - hol0).mean(-1)
            st = object_stats(d_c)
            r[mode] = {"frame0_meanabs_image": float(diff.mean()),
                       "frame0_meanabs_object": float(diff[m_c].mean()),
                       "frame0_frac_object_px_absdiff_gt_0.05": float((diff[m_c] > 0.05).mean()),
                       "silhouette_xor_px": int((m_c ^ m_h).sum()), "silhouette_iou": float((m_c & m_h).sum() / (m_c | m_h).sum()),
                       "object_px": int(m_c.sum()), "width_px": st["width_px"], "height_px": st["height_px"],
                       "peak_relief": st["peak_relief"], "mean_relief": st["mean_relief"],
                       "s0_allframes_meanabs": float(np.mean([np.abs(x - y).mean() for x, y in zip(seqs[(0.0, "convex")][2], seqs[(0.0, "hollow")][2])])),
                       "s0_dprime_ske_sigma_2_255": float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(seqs[(0.0, "convex")][2], seqs[(0.0, "hollow")][2]))) / (2 / 255)),
                       "s008_dprime_ske_sigma_2_255": float(np.sqrt(sum(((x - y) ** 2).sum() for x, y in zip(seqs[(0.08, "convex")][2], seqs[(0.08, "hollow")][2]))) / (2 / 255))}
            if cond == "inverted" and mode == "tex" and "upright" in built:
                vu_, fu_, au_ = built["upright"]
                up0 = make_object_sequence(renderer, vu_, fu_, 0.0, "convex", L, albedo=au_, noise=0.0, seed=3, texture_only=True)
                rot = up0[2][0][::-1, ::-1]; drot = up0[1][0].astype(np.float32)[::-1, ::-1]
                mm = m_c & (drot > 0) & (drot < 1.5)
                r[mode]["frame0_vs_rot180_upright_meanabs_object"] = float(np.abs(cvx0 - rot).mean(-1)[mm].mean())
                r[mode]["frame0_vs_rot180_upright_mask_xor_px"] = int((m_c ^ ((drot > 0) & (drot < 1.5))).sum())
            rows = [np.concatenate([(c * 255).astype(np.uint8) for c in seqs[(0.08, cls)][2]]
                                   + [np.clip(np.abs(cvx0 - hol0) * 5 * 255, 0, 255).astype(np.uint8)], 1) for cls in ["convex", "hollow"]]
            cv2.imwrite(os.path.join(out, f"sheet_{cond}_{mode}_s008.png"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
            overview[mode].append((cvx0 * 255).astype(np.uint8))
            if mode == "tex":
                dd = np.where(m_c, d_c, np.nan)
                lo_, hi_ = np.nanmin(dd), np.nanmax(dd)
                vis = np.where(m_c, (d_c - lo_) / max(hi_ - lo_, 1e-6), 1.0)
                overview["depth"].append(cv2.cvtColor(cv2.applyColorMap((vis * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB))
        res["conds"][cond] = r
        print(cond, json.dumps(r, default=float)[:600], flush=True)
    sheet = np.concatenate([np.concatenate(overview[k], 1) for k in ["tex", "shd", "depth"]], 0)
    cv2.imwrite(os.path.join(out, "overview_frame0_" + "_".join(conds) + ".png"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True, help="generic_neutral_mesh.obj")
    ap.add_argument("--model_dir", required=True, help="ICT FaceXModel files (identityNNN.obj)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", default="upright,inverted,nonface,id01,id02,id03,id04,id05")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = unit_tests(Renderer(), a.mesh, a.model_dir, a.out, a.conds.split(","))
    json.dump(res, open(os.path.join(a.out, "unit_tests.json"), "w"), indent=1, default=float)
    print(json.dumps(res["regression"], indent=1))
