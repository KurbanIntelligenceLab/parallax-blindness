"""F1: a 3D scene vs a flat print of the same photo, seen by a camera whose baseline grows from 0.

Source: one RGB image with ground-truth planar depth z and intrinsics K0. We build a grid mesh
(one vertex per pixel of a 2x-downsampled grid, vertex colours = image colours):
  class "scene": vertices at their true depth (a 2.5D height field; edges are kept as stretched
                 'rubber sheet' triangles)
  class "print": the same vertices pushed along their rays onto the fronto-parallel plane
                 z = median(z); this renders exactly like the photo from the reference camera.
Frames: k = 0..N-1. Frame 0 is the reference camera (identity). Frame k is rotated by a small
random yaw/pitch (pure rotation part) and translated by s * z_med * k/(N-1) along a random
in-plane direction. s = 0 is pure rotation: both classes give identical images (homographies).
Renders use a narrower FoV than the source so that rotations do not expose empty borders.
Pixel noise sigma (in [0,1] units) is added before 8-bit quantisation; noise seeds are shared by
the two classes so that only the geometry differs.
"""
import argparse, json, os
import numpy as np
import torch

RES = 518


def look(K, Rcw, tcw, near, far, res):
    """OpenCV camera (x right, y down, z forward) -> nvdiffrast clip matrix."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # x_ndc = 2u/res - 1, y_ndc = 2v/res - 1 with (u, v) OpenCV pixel coordinates; nvdiffrast
    # writes NDC y = -1 to output row 0, so output rows follow image rows (checked by a unit test)
    P = np.array([[2 * fx / res, 0, 2 * cx / res - 1, 0],
                  [0, 2 * fy / res, 2 * cy / res - 1, 0],
                  [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)],
                  [0, 0, 1, 0]], np.float32)
    T = np.eye(4, dtype=np.float32); T[:3, :3] = Rcw; T[:3, 3] = tcw
    return P @ T


def build_grid(rgb, z, K0, step=2, disc_thresh=None):
    """disc_thresh: if set, drop every triangle whose vertex depths span a discontinuity,
    max(z)/min(z) > 1 + disc_thresh (the 'rubber sheet' triangles across occlusion edges). The
    same face list is used for both classes, so frame 0 stays identical (the dropped cells show
    the grey background in both)."""
    h, w = z.shape
    vs, us = np.mgrid[0:h:step, 0:w:step]
    zz = z[vs, us]
    x = (us + 0.5 - K0[0, 2]) / K0[0, 0]
    y = (vs + 0.5 - K0[1, 2]) / K0[1, 1]
    rays = np.stack([x, y, np.ones_like(x)], -1)
    col = rgb[vs, us].astype(np.float32) / 255.0
    gh, gw = vs.shape
    idx = np.arange(gh * gw).reshape(gh, gw)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    faces = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    if disc_thresh is not None:
        fz = zz.reshape(-1)[faces]
        faces = faces[fz.max(1) <= (1 + disc_thresh) * fz.min(1)]
    return rays.reshape(-1, 3), zz.reshape(-1), col.reshape(-1, 3), faces.astype(np.int32)


class Renderer:
    def __init__(self):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.ctx = dr.RasterizeCudaContext()

    def render(self, verts, cols, faces, K, Rcw, tcw, res=RES, ss=2, tex=None):
        """tex = (image HxWx3 float32 in [0,1], per-vertex uv Nx2 in [0,1]): sample colour from the full-
        resolution texture instead of interpolating vertex colours (texture-mapped variant)."""
        dev = "cuda"
        near, far = 0.05, 1000.0
        M = torch.from_numpy(look(K * np.array([[ss, 1, ss], [1, ss, ss], [1, 1, 1]]), Rcw, tcw, near, far, res * ss)).to(dev)
        v = torch.from_numpy(verts).float().to(dev)
        vh = torch.cat([v, torch.ones_like(v[:, :1])], 1)
        clip = (vh @ M.T)[None]
        tri = torch.from_numpy(faces).to(dev)
        rast, _ = self.dr.rasterize(self.ctx, clip, tri, resolution=[res * ss, res * ss])
        if tex is None:
            col, _ = self.dr.interpolate(torch.from_numpy(cols).float().to(dev)[None], rast, tri)
        else:
            uv, _ = self.dr.interpolate(torch.from_numpy(tex[1]).float().to(dev)[None], rast, tri)
            col = self.dr.texture(torch.from_numpy(tex[0]).float().to(dev)[None].contiguous(), uv.contiguous(), filter_mode="linear")
        zc = (vh @ torch.from_numpy(np.r_[np.c_[Rcw, tcw], [[0, 0, 0, 1]]]).float().to(dev).T)[:, 2:3]
        depth, _ = self.dr.interpolate(zc[None].contiguous(), rast, tri)
        cov = (rast[..., 3:] > 0).float()
        col = col * cov + 0.5 * (1 - cov)
        col = torch.nn.functional.avg_pool2d(col.permute(0, 3, 1, 2), ss).permute(0, 2, 3, 1)[0]
        dep = torch.nn.functional.max_pool2d((depth * cov).permute(0, 3, 1, 2), ss).permute(0, 2, 3, 1)[0, ..., 0]
        return col.cpu().numpy(), dep.cpu().numpy(), cov.mean().item()


def euler(yaw, pitch):
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rx @ Ry


def look_at(C, target):
    """World-to-camera rotation (OpenCV axes) for a camera at C looking at target, zero roll."""
    z = target - C; z = z / np.linalg.norm(z)
    x = np.cross(np.array([0.0, 1.0, 0.0]), z); x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def make_sequence(renderer, rgb, z, K0, s, n_frames=4, render_fov_frac=0.75, rot_deg=1.5,
                  noise=2 / 255, seed=0, step=2, disc_thresh=None, rot_only_deg=None, shared_mask=False, texture=False):
    """disc_thresh None: pilot behaviour (rubber sheets kept). disc_thresh set (twin training data):
    the scene drops discontinuity-spanning triangles and gets a backdrop, the same photo pushed
    along its rays to 1.05 * max depth, so frame 0 stays identical and disocclusions show
    background texture instead of grey holes; the GT depth of backdrop pixels is 0 (no supervision).
    The print is always the full, continuous plane."""
    rng = np.random.default_rng(seed)
    rays, zz, col, faces = build_grid(rgb, z, K0, step, disc_thresh)
    faces_full = faces if disc_thresh is None else build_grid(rgb, z, K0, step)[3]
    n_faces_all = len(faces_full)
    z_bg = 1.05 * float(np.nanmax(zz))
    tex = None
    if texture:
        # texture-mapped variant (shortcut fix): uv of each grid vertex = its source pixel centre; texel
        # centres of nvdiffrast's texture are at (i + 0.5) / size, so frame 0 samples the photo itself
        vs_, us_ = np.mgrid[0:z.shape[0]:step, 0:z.shape[1]:step]
        uv = np.stack([(us_ + 0.5) / z.shape[1], (vs_ + 0.5) / z.shape[0]], -1).reshape(-1, 2).astype(np.float32)
        tex = (rgb.astype(np.float32) / 255.0, uv)
    z_med = float(np.nanmedian(zz))
    h0, w0 = z.shape
    fov_src = 2 * np.arctan(min(h0, w0) / 2 / K0[0, 0])
    f_r = (RES / 2) / np.tan(render_fov_frac * fov_src / 2)
    K = np.array([[f_r, 0, RES / 2], [0, f_r, RES / 2], [0, 0, 1.0]])
    cx0 = (K0[0, 2] - w0 / 2) / K0[0, 0]; cy0 = (K0[1, 2] - h0 / 2) / K0[1, 1]
    phi = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(phi), 0.3 * np.sin(phi), 0.0]); direction /= np.linalg.norm(direction)
    cams = []
    if rot_only_deg is not None:
        # pure-rotation sequence (no baseline): frame k rotated by rot_only_deg * k/(N-1) about one random
        # axis; scene and print give the same images (D8 training sequences, D9 eval control)
        from scipy.spatial.transform import Rotation as Rot
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    for k in range(n_frames):
        if k == 0:
            R = np.eye(3); C = np.zeros(3)
        elif rot_only_deg is not None:
            R = Rot.from_rotvec(ax * np.radians(rot_only_deg) * k / (n_frames - 1)).as_matrix(); C = np.zeros(3)
        else:
            # translate along the baseline and keep fixating the scene point at the reference
            # image centre (so the print stays in view at large s), plus a small random rotation
            C = s * z_med * (k / (n_frames - 1)) * direction      # camera centre in world
            J = euler(np.radians(rng.uniform(-rot_deg, rot_deg)), np.radians(rng.uniform(-rot_deg, rot_deg)))
            R = J @ look_at(C, np.array([0.0, 0.0, z_med]))
        cams.append((R, -R @ C))
    noise_rng = np.random.default_rng(seed + 99991)
    noises = [noise_rng.normal(0, noise, (RES, RES, 3)).astype(np.float32) for _ in range(n_frames)]
    out, cover = {}, {}
    for cls in ["scene", "print"]:
        depth = zz if cls == "scene" else np.full_like(zz, z_med)
        verts = (rays * depth[:, None]).astype(np.float32)
        mesh_dep = None; tex_img = tex
        if cls == "print":
            mesh_img = (verts, col, faces_full)
        elif disc_thresh is None:
            mesh_img = (verts, col, faces)
        else:
            vb = (rays * z_bg).astype(np.float32)
            mesh_img = (np.concatenate([verts, vb]), np.concatenate([col, col]), np.concatenate([faces, faces_full + len(verts)]).astype(np.int32))
            mesh_dep = (verts, col, faces)
            if tex is not None:
                tex_img = (tex[0], np.concatenate([tex[1], tex[1]]))      # backdrop vertices reuse the same uv
        frames, depths, covs, clean = [], [], [], []
        for k, (R, t) in enumerate(cams):
            Rf, tf = R.astype(np.float32), t.astype(np.float32)
            c, d, cov = renderer.render(*mesh_img, K, Rf, tf, tex=tex_img)
            if mesh_dep is not None:
                d = renderer.render(*mesh_dep, K, Rf, tf)[1]
            frames.append(np.clip(np.round((c + noises[k]) * 255), 0, 255).astype(np.uint8))
            depths.append(d.astype(np.float16))
            covs.append(float((d > 0).mean()))
            clean.append(c)
        out[cls] = (frames, depths, clean)
        cover[cls] = covs
    if shared_mask and disc_thresh is not None:
        # proposed D3 fix (shortcut audit): pixels where the scene shows no surface (backdrop / hole; GT
        # depth 0) are grey in BOTH classes and have no GT in either, frame by frame (as D4 for traj twins)
        for k in range(n_frames):
            hole = (out["scene"][1][k] == 0) | (out["print"][1][k] == 0)
            for cls in ["scene", "print"]:
                fr = out[cls][0][k].copy(); fr[hole] = np.clip(np.round((0.5 + noises[k][hole]) * 255), 0, 255).astype(np.uint8)
                out[cls][0][k] = fr
                d = out[cls][1][k].copy(); d[hole] = 0; out[cls][1][k] = d
                c = out[cls][2][k].copy(); c[hole] = 0.5; out[cls][2][k] = c
    # SKE ideal observer on the clean renders, same noise sigma (frame 0 is identical by construction)
    diff = np.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(out["scene"][2], out["print"][2])))
    meta = {"family": "F1", "s": s, "z_med": z_med, "K": K.tolist(), "n_frames": n_frames,
            "cams": [{"R_cw": R.tolist(), "t_cw": t.tolist()} for R, t in cams],
            "noise": noise, "seed": seed, "dprime_ske": float(diff / noise) if noise > 0 else None,
            "disc_thresh": disc_thresh, "dropped_tri_frac": 1 - len(faces) / n_faces_all, "depth_cover": cover,
            "backdrop_z": z_bg if disc_thresh is not None else None, "rot_only_deg": rot_only_deg, "shared_mask": shared_mask,
            "texture": texture}
    return out, meta


def save_sequence(out, meta, root, tag):
    import cv2
    for cls, (frames, depths, _) in out.items():
        d = os.path.join(root, cls, tag)
        os.makedirs(d, exist_ok=True)
        for k, fr in enumerate(frames):
            cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=np.stack(depths))
        json.dump({**meta, "cls": cls}, open(os.path.join(d, "meta.json"), "w"))
