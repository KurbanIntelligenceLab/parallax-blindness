"""T7: relief-family counterfactual twins (identical reference view, different relief along the reference rays).

Scene: one Google Scanned Objects mesh (full 3D, textured; fetch_relief_assets.py) floating in front of a large
background plane (Poly Haven texture, random slant <= 20 deg, 96 x 96 quads, covering camera-0 directions up to
fov/2 + 20 deg), seen by reference camera 0 (identity
pose, OpenCV axes). Relief transform along the rays of camera 0: a vertex v with camera-0 depth z = v_z moves along its
ray to z' = z_c + lam (z - z_c), v' = v z'/z. z_c = median visible depth of the object in frame 0 (the cameras fixate
(0, 0, z_c); with the frame median, mostly on the background plane, the object's position in a single later frame
would reveal its parallax relative to the near-centred frame 0).
Texture is attached to camera-0 rays: a surface point keeps the texture coordinate of the original surface point on
the same camera-0 ray. Per-vertex attributes (rho u, rho v, rho), rho = z'/z, are interpolated perspective-correctly
in any view and divided (exact for planar triangles), so frame 0 of every twin is the same image up to float rounding.
Colours are texture only (no shading, nothing view-dependent); mip-mapped sampling with analytic uv derivatives,
2 x 2 supersampling (as stim_f1_print.Renderer).
Twin pair (lam = 1, lam'):
  lam' >= 0 (shallow / flat print / exaggerated): the rule is applied to the whole scene, object AND background plane,
    so the whole frame is a metamer. Depth order along camera-0 rays is preserved, so frame-0 visibility is unchanged.
    lam' = 0 puts every layer on the plane z = z_c; coincident layers are ordered by their original camera-0 depth
    (depth-test key), which is exact for a plane. lam' > 1 is capped per scene so that every vertex keeps z' >= 0.3 z_c.
  lam' < 0 (hollow): a global inversion reverses all depth order (the background plane would move in front of the
    object and hide it). Instead the object's camera-0 visible shell (triangles with no visible sample in a 3x camera-0
    visibility buffer that are back-facing or whose centroid is hidden are removed) is inverted about its own mid-depth
    z_o, z' = z_o + lam' (z - z_o), and the background plane is kept, as in the F3 hollow face (stim_f3_face.py).
    Hidden parts of partially visible triangles can still change frame-0 visibility; that change is measured per pair
    (vis_change_frac: share of frame-0 pixels whose visible triangle differs) and pairs above 1% are not written (the
    same rule applies to every family; for lam' >= 0 the change is float-level). Pairs whose later frames are not fully
    covered by the scene (< 99.9% of pixels with depth, in either twin) are not written either.
Frames (stim_f1_print camera logic): frame 0 = camera 0; frame k = translation s z_c k/3 along a random, mostly
horizontal direction, fixating (0, 0, z_c), plus a +-1.5 deg random rotation; s = 0: rotation only. Both twins get the
same cameras and the same per-frame pixel noise (sigma 2/255). Frame 0 of the lam' twin is stored as the lam = 1 render
(bitwise identical); the independent lam' render of frame 0 is compared per pair (frame0_* keys).
Per pair: lam', s, GT depth of both twins (camera-k z, float16), cameras, and the GT image-plane flow difference between
the twins: every frame-0 pixel's two surface points (one per twin, same camera-0 ray) are projected into frame k;
|u_A - u_B| in px, median / 90th / 99th percentile / mean / max / share > 0.5 px and > 1 px per frame, over all pixels,
over pixels whose points are visible in frame k in both twins ("cov") and over the object pixels ("obj"). Pair-level
gate statistics in the index: the last frame (flow_med, flow_p90, flow_p99, flow_frac_gt1, flow_obj_*).
Output as gen_twins: <root>/{scene,print}/<tag>/{00..03.png, gt_depth.npz, meta.json} and <root>/index_<k>of<n>.jsonl
('scene' = lam 1, 'print' = lam'); src_scene = object id (audit groups), volume = object split (train / val).
Objects and textures are split by id (crc32 % 5 == 0 -> val); a val object always gets a val texture.
Usage: relief_twins.py --assets <dir> --objects <list> --out <root> [--draws 2 --levels ... --shard k/n] | --test
"""
import argparse, json, os, time, zlib
import numpy as np
import cv2
import torch
from stim_f1_print import euler, look_at, RES

NOISE = 2 / 255
SS = 2                  # colour supersampling
HI = 3                  # camera-0 visibility buffer factor (shell culling)
LEVELS = [0.0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32]
FAMILIES = {"print": (0.0, 0.0), "shallow": (0.1, 0.75), "exaggerated": (1.25, 2.5), "hollow": (-1.5, -0.25)}
MIN_ZP = 0.3            # exaggeration / hollow cap: every vertex keeps z' >= MIN_ZP * z_c
VIS_MAX = 0.01          # pairs with a larger frame-0 visibility change (in practice hollow ones) are not written
COVER_MIN = 0.999       # pairs with a later frame less covered by the scene (empty grey background) are not written


def split_of(name):
    return "val" if zlib.crc32(name.encode()) % 5 == 0 else "train"


def h32(s):
    return zlib.crc32(s.encode())


# ----------------------------------------------------------------------------- assets and scene layout

def fill_gutter(img):
    """Push-pull fill of the empty (pure black) atlas gutter, so coarse mip levels do not bleed black into UV-island
    borders (texture prep only; identical for both twins)."""
    x = img.astype(np.float32); w = (img.sum(-1) > 0).astype(np.float32)
    if w.all():
        return img
    pyr = [(x * w[..., None], w)]
    while min(pyr[-1][1].shape) > 1:
        c, ww = pyr[-1]
        h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        pyr.append((cv2.resize(c, (w2, h2), interpolation=cv2.INTER_AREA), cv2.resize(ww, (w2, h2), interpolation=cv2.INTER_AREA)))
    col = pyr[-1][0] / np.maximum(pyr[-1][1], 1e-8)[..., None]
    for c, ww in reversed(pyr[:-1]):
        up = cv2.resize(col, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        own = c / np.maximum(ww, 1e-8)[..., None]
        a = np.clip(ww, 0, 1)[..., None]
        col = np.where(ww[..., None] > 0.999, own, a * own + (1 - a) * up)
    out = np.where(w[..., None] > 0, x, col)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def load_object(assets, name):
    m = np.load(os.path.join(assets, "gso", name, "mesh.npz"))
    tex = cv2.imread(os.path.join(assets, "gso", name, "texture.png"), cv2.IMREAD_COLOR)[..., ::-1]
    return m["v"].astype(np.float64), m["uv"].astype(np.float32), m["f"].astype(np.int64), np.ascontiguousarray(fill_gutter(tex))


def load_wall_tex(assets, tid):
    img = cv2.imread(os.path.join(assets, "polyhaven", f"{tid}.jpg"), cv2.IMREAD_COLOR)[..., ::-1]
    p2 = lambda n: 1 << int(np.floor(np.log2(n)))
    h, w = img.shape[:2]
    if (h, w) != (p2(h), p2(w)) or max(h, w) > 2048:
        img = cv2.resize(img, (min(p2(w), 2048), min(p2(h), 2048)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img)


def rodrigues(axis, ang):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    A = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * A + (1 - np.cos(ang)) * A @ A


def compose(v, rng, grid=97):
    """Object pose, intrinsics and background plane (camera 0 = identity, OpenCV axes). GSO models are z-up."""
    fov = np.radians(rng.uniform(40, 55))
    f = (RES / 2) / np.tan(fov / 2)
    K = np.array([[f, 0, RES / 2], [0, f, RES / 2], [0, 0, 1.0]])
    c = 0.5 * (v.min(0) + v.max(0)); r = float(np.linalg.norm(v - c, axis=1).max())
    az, el, roll = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(5, 45)), np.radians(rng.uniform(-10, 10))
    Rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    Rx = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    B = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)         # object up (+z) -> image up (-y)
    R = Rz(roll) @ Rx(el) @ B @ Rz(az)                               # el > 0: the camera looks down on the object
    q = rng.uniform(0.60, 0.95)                                      # projected bounding radius / half image
    d = 1.0 / np.sin(np.arctan(q * np.tan(fov / 2)))                 # object scaled to a unit bounding sphere
    off = rng.uniform(-0.1, 0.1, 2) * d * np.tan(fov / 2)
    V = (v - c) @ R.T / r + np.array([off[0], off[1], d])
    tilt, beta = np.radians(rng.uniform(0, 20)), rng.uniform(0, 2 * np.pi)
    n = rodrigues([np.cos(beta), np.sin(beta), 0.0], tilt) @ np.array([0, 0, -1.0])   # plane normal, toward camera
    z_w = d + rng.uniform(1.0, 2.0)
    while np.min((V - np.array([0, 0, z_w])) @ n) < 0.25:           # object at least 0.25 in front of the plane
        z_w += 0.05
    p_w = np.array([0, 0, z_w])
    e1 = np.cross(n, [0, 1.0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    m = np.tan(fov / 2 + np.radians(20))                             # plane covers camera-0 directions up to fov/2 + 20 deg
                                                                     # (fixation turns frame 3 by up to ~18 deg at s = 0.32)
    corners = np.array([[sx * m, sy * m, 1.0] for sx in (-1, 1) for sy in (-1, 1)])
    P = corners * ((p_w @ n) / (corners @ n))[:, None]
    pa, pb = (P - p_w) @ e1, (P - p_w) @ e2                          # footprint corners in the plane (asymmetric if slanted)
    a_, b_ = np.meshgrid(np.linspace(pa.min(), pa.max(), grid), np.linspace(pb.min(), pb.max(), grid))
    Vw = p_w + a_.reshape(-1, 1) * e1 + b_.reshape(-1, 1) * e2
    L = 2 * z_w * np.tan(fov / 2)                                    # camera-0 footprint width at the plane centre
    gam, tiles = rng.uniform(0, 2 * np.pi), rng.uniform(1.0, 2.0)    # texture repeats per footprint width
    ua = (np.cos(gam) * a_ - np.sin(gam) * b_) / L * tiles + rng.uniform(0, 1)
    va = (np.sin(gam) * a_ + np.cos(gam) * b_) / L * tiles + rng.uniform(0, 1)
    UVw = np.stack([ua, va], -1).reshape(-1, 2).astype(np.float32)
    idx = np.arange(grid * grid).reshape(grid, grid)
    A, Bq, C, D = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    Fw = np.concatenate([np.stack([A, C, Bq], -1).reshape(-1, 3), np.stack([Bq, C, D], -1).reshape(-1, 3)])
    lay = {"fov_deg": float(np.degrees(fov)), "obj_dist": float(d), "obj_scale": 1.0 / r, "obj_q": float(q),
           "obj_R": R.tolist(), "obj_offset": off.tolist(), "wall_point": p_w.tolist(), "wall_normal": n.tolist(),
           "wall_tilt_deg": float(np.degrees(tilt)), "wall_extent": [float(pa.min()), float(pa.max()), float(pb.min()), float(pb.max())],
           "wall_tiles": float(tiles), "wall_min_depth": float(Vw[:, 2].min())}
    return K, V, Vw, UVw, Fw.astype(np.int64), lay


def cameras(z_c, s, rng, n_frames=4, rot_deg=1.5):
    """stim_f1_print.make_sequence camera logic (translation s z_c k/(N-1), fixation of (0, 0, z_c), jitter)."""
    phi = rng.uniform(0, 2 * np.pi)
    direction = np.array([np.cos(phi), 0.3 * np.sin(phi), 0.0]); direction /= np.linalg.norm(direction)
    cams = []
    for k in range(n_frames):
        if k == 0:
            R = np.eye(3); C = np.zeros(3)
        else:
            C = s * z_c * (k / (n_frames - 1)) * direction
            J = euler(np.radians(rng.uniform(-rot_deg, rot_deg)), np.radians(rng.uniform(-rot_deg, rot_deg)))
            R = J @ look_at(C, np.array([0.0, 0.0, z_c]))
        cams.append((R, -R @ C))
    return cams


# ----------------------------------------------------------------------------- GPU scene

class Scene:
    """lam = 1 scene on the GPU: object + background plane, textures with mip-maps, camera-0 renders."""

    def __init__(self, dr, ctx, K, V_obj, uv_obj, F_obj, tex_obj, V_wall, uv_wall, F_wall, tex_wall):
        self.dr, self.ctx, self.K = dr, ctx, K
        self.nvo, self.nfo = len(V_obj), len(F_obj)
        self.V = np.concatenate([V_obj, V_wall])                        # float64, camera-0 = world
        self.uv = np.concatenate([uv_obj, uv_wall]).astype(np.float32)
        self.F = np.concatenate([F_obj, F_wall + self.nvo]).astype(np.int32)
        self.mat = torch.from_numpy(np.r_[np.zeros(len(F_obj)), np.ones(len(F_wall))].astype(np.int64)).cuda()
        self.tex = [torch.from_numpy(t.astype(np.float32) / 255).cuda()[None].contiguous() for t in (tex_obj, tex_wall)]
        self.mip = [dr.texture_construct_mip(t) for t in self.tex]
        self.near, self.far = 0.5 * float(self.V[:, 2].min()), 2.0 * float(self.V[:, 2].max())   # camera 0 only, until z_c is known
        g = self.geometry(1.0)
        d0, id0, _ = self.render(g, np.eye(3), np.zeros(3), color=False)
        self.D0, self.id0 = d0, id0
        objpx = (id0 >= 0) & (id0 < self.nfo)
        self.z_med_frame = float(np.median(d0[d0 > 0]))
        # centre depth = median visible depth of the OBJECT (frame median if it covers < 1%): the cameras fixate it, so the
        # object stays near the image centre in every frame of every twin and its position in one frame carries no parallax
        self.z_c = float(np.median(d0[objpx])) if objpx.mean() >= 0.01 else self.z_med_frame
        self.cover0 = float((d0 > 0).mean())
        self.near, self.far = 0.05 * self.z_c, 60.0 * self.z_c
        # camera-0 visibility buffer (HI x) for the hollow shell
        dh, idh, _ = self.render(g, np.eye(3), np.zeros(3), color=False, res=RES * HI)
        cnt = np.bincount(idh[idh >= 0], minlength=len(self.F))[:self.nfo]
        a, b, c = (self.V[self.F[:self.nfo, i]] for i in range(3))
        back = (np.cross(b - a, c - a) * a).sum(1) > 0
        cen = (a + b + c) / 3
        Kh = K * np.array([[HI, 1, HI], [1, HI, HI], [1, 1, 1]])
        uu = np.clip(np.floor(Kh[0, 0] * cen[:, 0] / cen[:, 2] + Kh[0, 2]).astype(int), 0, RES * HI - 1)
        vv = np.clip(np.floor(Kh[1, 1] * cen[:, 1] / cen[:, 2] + Kh[1, 2]).astype(int), 0, RES * HI - 1)
        dd = dh[vv, uu]
        hidden = (dd > 0) & (cen[:, 2] > dd * 1.002)
        self.shell = (cnt > 0) | ~(back | hidden)
        self.obj_px0 = float((self.id0[(self.id0 >= 0)] < self.nfo).sum() / self.id0.size)

    # -- geometry of a twin
    def geometry(self, lam, mode=None):
        """mode None: the T7 rule (global for lam >= 0, object visible shell for lam < 0). Diagnostics:
        'global_full' (rule on everything, no culling) and 'object_full' (object only, no culling)."""
        z = self.V[:, 2]
        F, fid = self.F, np.arange(len(self.F))
        key = None
        if lam == 1.0 and mode is None:
            zp = z.copy(); info = {}
        elif (lam >= 0 and mode is None) or mode == "global_full":
            zp = self.z_c + lam * (z - self.z_c); info = {"z_c": self.z_c}
            if lam == 0:
                iz = 1.0 / z
                key = (1.0 - 2.0 * (iz - iz.min()) / (iz.max() - iz.min() + 1e-12)).astype(np.float64)
        else:
            if mode == "object_full":
                keep = np.ones(self.nfo, bool)
            else:
                keep = self.shell
            F = np.concatenate([self.F[:self.nfo][keep], self.F[self.nfo:]])
            fid = np.concatenate([np.nonzero(keep)[0], np.arange(self.nfo, len(self.F))])
            used = np.unique(self.F[:self.nfo][keep])
            z_o = 0.5 * (z[used].min() + z[used].max())
            zp = z.copy(); zp[:self.nvo] = z_o + lam * (z[:self.nvo] - z_o)
            info = {"z_o": float(z_o), "n_tri_kept": int(keep.sum()), "n_tri_obj": int(self.nfo)}
        rho = zp / z
        V = self.V * rho[:, None]
        attr = np.concatenate([self.uv * rho[:, None], rho[:, None]], 1).astype(np.float32)
        return {"V": V, "attr": attr, "F": F.astype(np.int32), "fid": fid, "key": key, "lam": lam, "info": info}

    def lam_cap(self, lam):
        """Largest |lam'| of the same sign that keeps the scene valid (z' >= MIN_ZP z_c; hollow shell in front of the
        background plane along its own camera-0 rays)."""
        z = self.V[:, 2]
        if lam > 1:
            m = z < self.z_c
            return float(np.min((1 - MIN_ZP) * self.z_c / (self.z_c - z[m]))) if m.any() else np.inf
        if lam < 0:
            used = np.unique(self.F[:self.nfo][self.shell]); zs = z[used]; Vs = self.V[used]
            z_o = 0.5 * (zs.min() + zs.max())
            p_w, n = self.wall
            ray = Vs / zs[:, None]
            Dw = (p_w @ n) / (ray @ n)
            caps = []
            fr = zs < z_o
            if fr.any():
                caps.append(np.min((0.97 * Dw[fr] - z_o) / (z_o - zs[fr])))
            bk = zs > z_o
            if bk.any():
                caps.append(np.min((z_o - MIN_ZP * self.z_c) / (zs[bk] - z_o)))
            return float(min(caps)) if caps else np.inf
        return np.inf

    # -- rendering
    def clip(self, Vk, K, res, key):
        """OpenCV camera -> clip space (as stim_f1_print.look). key (lam' = 0 print): clip z = 0.9 w_min key, i.e. the
        depth-test value z/w of a fragment is (3D-affine interpolation of key) / w; coincident fragments share w, so they
        are ordered exactly by key = affine function of the ORIGINAL camera-0 inverse depth (nearer layer wins)."""
        x, y, z = Vk[:, 0], Vk[:, 1], Vk[:, 2]
        n, f = self.near, self.far
        X = 2 * K[0, 0] / res * x + (2 * K[0, 2] / res - 1) * z
        Y = 2 * K[1, 1] / res * y + (2 * K[1, 2] / res - 1) * z
        Z = (f + n) / (f - n) * z - 2 * f * n / (f - n) if key is None else 0.9 * float(z[z > 0].min()) * key
        return np.stack([X, Y, Z, z], 1).astype(np.float32)

    def render(self, g, R, t, color=True, res=RES, ss=SS):
        """-> (depth [res,res] camera-k z (0 = empty), id map [res,res] original triangle index (-1 = empty),
        colour [res,res,3] float32 or None)."""
        dr = self.dr
        Vk = g["V"] @ R.T + t
        tri = torch.from_numpy(g["F"]).cuda()
        fid = torch.from_numpy(g["fid"]).cuda()
        attr = torch.from_numpy(g["attr"]).cuda()[None]
        zk = torch.from_numpy(Vk[:, 2:3].astype(np.float32)).cuda()[None]
        key = g["key"]
        fr = res / RES
        Kr = self.K * np.array([[fr, 1, fr], [1, fr, fr], [1, 1, 1]])
        pos = torch.from_numpy(self.clip(Vk, Kr, res, key)).cuda()[None]
        rast, _ = dr.rasterize(self.ctx, pos, tri, resolution=[res, res])
        cov = rast[..., 3] > 0
        dep, _ = dr.interpolate(zk, rast, tri)
        dep = torch.where(cov, dep[..., 0], torch.zeros_like(dep[..., 0]))[0]
        ids = torch.where(cov, fid[(rast[..., 3].long() - 1).clamp(min=0)], torch.full_like(rast[..., 3].long(), -1))[0]
        col = None
        if color:
            Ks = Kr * np.array([[ss, 1, ss], [1, ss, ss], [1, 1, 1]])
            pos2 = torch.from_numpy(self.clip(Vk, Ks, res * ss, key)).cuda()[None]
            r2, r2db = dr.rasterize(self.ctx, pos2, tri, resolution=[res * ss, res * ss], grad_db=True)
            a, da = dr.interpolate(attr, r2, tri, rast_db=r2db, diff_attrs="all")
            c2 = r2[..., 3:] > 0
            Bv = torch.where(c2, a[..., 2:3], torch.ones_like(a[..., 2:3]))
            uv = a[..., :2] / Bv
            uv_da = torch.cat([(da[..., 0:1] - uv[..., 0:1] * da[..., 4:5]) / Bv, (da[..., 1:2] - uv[..., 0:1] * da[..., 5:6]) / Bv,
                               (da[..., 2:3] - uv[..., 1:2] * da[..., 4:5]) / Bv, (da[..., 3:4] - uv[..., 1:2] * da[..., 5:6]) / Bv], -1)
            uv = torch.where(c2, uv, torch.zeros_like(uv)).contiguous()
            uv_da = torch.where(c2, uv_da, torch.zeros_like(uv_da)).contiguous()
            co = dr.texture(self.tex[0], uv, uv_da, mip=self.mip[0], filter_mode="linear-mipmap-linear", boundary_mode="clamp")
            cw = dr.texture(self.tex[1], uv, uv_da, mip=self.mip[1], filter_mode="linear-mipmap-linear", boundary_mode="wrap")
            gid = fid[(r2[..., 3].long() - 1).clamp(min=0)]
            m = self.mat[gid][..., None]
            c = torch.where(m == 0, co, cw)
            c = torch.where(c2, c, torch.full_like(c, 0.5))
            col = torch.nn.functional.avg_pool2d(c.permute(0, 3, 1, 2), ss).permute(0, 2, 3, 1)[0].cpu().numpy()
        return dep.cpu().numpy(), ids.cpu().numpy(), col


# ----------------------------------------------------------------------------- pair

def pix_rays(K):
    vv, uu = np.mgrid[0:RES, 0:RES].astype(np.float64)
    return np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0], (vv + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)


def flow_stats(K, cams, depA, depB, obj_mask=None):
    """GT image-plane flow difference between the twins, per frame k >= 1 (see module docstring). Regions: all frame-0
    pixels, pixels visible in frame k in both twins (cov), and the object pixels of the lam = 1 frame 0 (obj)."""
    r = pix_rays(K)
    DA, DB = depA[0].astype(np.float64), depB[0].astype(np.float64)
    ok0 = (DA > 0) & (DB > 0)
    objm = obj_mask[ok0] if obj_mask is not None else np.zeros(int(ok0.sum()), bool)
    XA, XB = r[ok0] * DA[ok0][:, None], r[ok0] * DB[ok0][:, None]
    out = []
    for k in range(1, len(cams)):
        R, t = cams[k]
        res = {}
        uvs, vis = [], []
        for X, dk in ((XA, depA[k]), (XB, depB[k])):
            Xk = X @ R.T + t
            u = K[0, 0] * Xk[:, 0] / Xk[:, 2] + K[0, 2]; v = K[1, 1] * Xk[:, 1] / Xk[:, 2] + K[1, 2]
            ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
            inb = (Xk[:, 2] > 0) & (ui >= 0) & (ui < RES) & (vi >= 0) & (vi < RES)
            dd = np.zeros(len(u)); dd[inb] = dk[vi[inb], ui[inb]]
            vis.append(inb & (np.abs(dd - Xk[:, 2]) < 0.01 * Xk[:, 2]))
            uvs.append(np.stack([u, v], 1))
        delta = np.linalg.norm(uvs[0] - uvs[1], axis=1)
        fin = np.isfinite(delta)
        for name, m in (("all", fin), ("cov", vis[0] & vis[1] & fin), ("obj", objm & fin)):
            x = delta[m]
            res[name] = {"n": int(m.sum()), "med": float(np.median(x)) if len(x) else None,
                         "p90": float(np.percentile(x, 90)) if len(x) else None,
                         "p99": float(np.percentile(x, 99)) if len(x) else None,
                         "mean": float(x.mean()) if len(x) else None, "max": float(x.max()) if len(x) else None,
                         "frac_gt05": float((x > 0.5).mean()) if len(x) else None, "frac_gt1": float((x > 1).mean()) if len(x) else None}
        out.append(res)
    return out


def make_pair(sc, lam, s, seed, n_frames=4, noise=NOISE, diag=False):
    rng = np.random.default_rng(seed)
    cams = cameras(sc.z_c, s, rng, n_frames)
    gA, gB = sc.geometry(1.0), sc.geometry(lam)
    nrng = np.random.default_rng(seed + 99991)
    noises = [nrng.normal(0, noise, (RES, RES, 3)).astype(np.float32) for _ in range(n_frames)]
    q8 = lambda c, k: np.clip(np.round((c + noises[k]) * 255), 0, 255).astype(np.uint8)
    out = {"scene": ([], [], [], []), "print": ([], [], [], [])}      # frames uint8, depth f32, clean colour, id maps
    for cls, g in (("scene", gA), ("print", gB)):
        for k, (R, t) in enumerate(cams):
            d, ids, c = sc.render(g, R, t)
            out[cls][0].append(q8(c, k)); out[cls][1].append(d); out[cls][2].append(c); out[cls][3].append(ids)
    cA, cB = out["scene"][2][0], out["print"][2][0]
    f0 = {"frame0_indep_maxabs": float(np.abs(cA - cB).max()), "frame0_indep_meanabs": float(np.abs(cA - cB).mean()),
          "frame0_indep_frac_gt2": float((np.abs(cA - cB).max(-1) > 2 / 255).mean()),
          "frame0_indep_uint8_neq": float((out["scene"][0][0] != out["print"][0][0]).mean()),
          "vis_change_frac": float((out["scene"][3][0] != out["print"][3][0]).mean())}
    out["print"][0][0] = out["scene"][0][0].copy()                   # stored frame 0: the lam = 1 render, both twins
    idA = out["scene"][3][0]
    fl = flow_stats(sc.K, cams, out["scene"][1], out["print"][1], obj_mask=(idA >= 0) & (idA < sc.nfo))
    meta = {"lam": float(lam), "s": float(s), "z_c": sc.z_c, "z_med_frame": sc.z_med_frame, "K": sc.K.tolist(), "n_frames": n_frames, "noise": noise,
            "seed": int(seed), "cams": [{"R_cw": R.tolist(), "t_cw": t.tolist()} for R, t in cams], "flow": fl,
            "geom_print": gB["info"], "depth_cover": [float((d > 0).mean()) for d in out["print"][1]],
            "depth_cover_scene": [float((d > 0).mean()) for d in out["scene"][1]], **f0}
    return out, meta


def save_pair(out, meta, root, tag, base):
    dirs = {}
    for cls in ("scene", "print"):
        frames, depths = out[cls][0], out[cls][1]
        d = os.path.join(root, cls, tag)
        os.makedirs(d, exist_ok=True)
        for k, fr in enumerate(frames):
            cv2.imwrite(os.path.join(d, f"{k:02d}.png"), cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        np.savez_compressed(os.path.join(d, "gt_depth.npz"), depth=np.stack(depths).astype(np.float16))
        json.dump({**base, **meta, "cls": cls, "lam_twin": 1.0 if cls == "scene" else meta["lam"]}, open(os.path.join(d, "meta.json"), "w"))
        dirs[cls] = d
    last = meta["flow"][-1] if meta["flow"] else {"all": {}, "cov": {}, "obj": {}}
    return {"tag": tag, "s": meta["s"], "s_achieved": meta["s"], "lam": meta["lam"], "family": base["family"],
            "scene_dir": dirs["scene"], "print_dir": dirs["print"], "src_scene": base["object"], "volume": base["split"],
            "object": base["object"], "wall_tex": base["wall_tex"],
            "flow_med": last["all"].get("med"), "flow_p90": last["all"].get("p90"), "flow_p99": last["all"].get("p99"),
            "flow_frac_gt1": last["all"].get("frac_gt1"), "flow_cov_med": last["cov"].get("med"), "flow_cov_p90": last["cov"].get("p90"),
            "flow_obj_med": last["obj"].get("med"), "flow_obj_p90": last["obj"].get("p90"), "obj_px_frac0": base["obj_px_frac0"],
            "vis_change_frac": meta["vis_change_frac"], "frame0_indep_maxabs": meta["frame0_indep_maxabs"],
            "t_scene": None, "t_print": None}


def draw_family(rng, which):
    """which: list of family names to choose from uniformly."""
    fam = which[int(rng.integers(len(which)))]
    lo, hi = FAMILIES[fam]
    return fam, (0.0 if fam == "print" else float(rng.uniform(lo, hi)))


def build_scene(dr, ctx, assets, obj, wall_ids, rng, cache):
    v, uv, f, tex = cache["obj"]
    K, V, Vw, UVw, Fw, lay = compose(v, rng)
    tid = wall_ids[int(rng.integers(len(wall_ids)))]
    sc = Scene(dr, ctx, K, V, uv, f, tex, Vw, UVw, Fw, load_wall_tex(assets, tid))
    sc.wall = (np.asarray(lay["wall_point"]), np.asarray(lay["wall_normal"]))
    return sc, tid, lay


# ----------------------------------------------------------------------------- unit tests

def bilinear(img, x, y):
    """img [H,W,C], pixel-index coordinates (centre of pixel j at j)."""
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001); y = np.clip(y, 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); wx, wy = (x - x0)[:, None], (y - y0)[:, None]
    return ((1 - wx) * (1 - wy) * img[y0, x0] + wx * (1 - wy) * img[y0, x0 + 1] + (1 - wx) * wy * img[y0 + 1, x0]
            + wx * wy * img[y0 + 1, x0 + 1])


def h_resid(a, b):
    from gen_twins import h_residual
    return h_residual(a, b)


def unit_tests(dr, ctx, assets, objects, wall_ids, out):
    res = {"pairs": [], "diag_hollow": []}
    sheet_rows = []
    for oi, obj in enumerate(objects):
        cache = {"obj": load_object(assets, obj)}
        rng = np.random.default_rng(h32("test/" + obj))
        sc, tid, lay = build_scene(dr, ctx, assets, obj, wall_ids, rng, cache)
        cap_ex, cap_ho = sc.lam_cap(2.0), sc.lam_cap(-1.0)
        lams = [1.0, 0.0, 0.5] + ([min(2.0, cap_ex)] if cap_ex >= 1.25 else []) + [l for l in (-0.5, -1.0) if -l <= cap_ho]
        res.setdefault("scenes", []).append({"object": obj, "z_c": sc.z_c, "z_med_frame": sc.z_med_frame, "obj_px_frac": sc.obj_px0,
                                             "cap_exaggerated": cap_ex, "cap_hollow": cap_ho, "lams": lams})
        # hollow diagnostics: frame-0 visibility change of the naive alternatives vs the chosen visible shell
        for mode in ("global_full", "object_full", None):
            g = sc.geometry(-1.0 if mode else -min(1.0, cap_ho), mode)
            d, ids, c = sc.render(g, np.eye(3), np.zeros(3))
            d1, ids1, c1 = sc.render(sc.geometry(1.0), np.eye(3), np.zeros(3))
            res["diag_hollow"].append({"object": obj, "mode": mode or "visible_shell", "lam": g["lam"],
                                       "vis_change_frac": float((ids != ids1).mean()),
                                       "colour_change_frac_gt2": float((np.abs(c - c1).max(-1) > 2 / 255).mean()),
                                       "object_px_frac": sc.obj_px0, **g["info"]})
        for s in (0.0, 0.08, 0.32):
            for lam in lams:
                o, m = make_pair(sc, lam, s, seed=h32(f"test/{obj}/{s}/{lam}"), noise=0.0)
                A, Bt = o["scene"], o["print"]
                row = {"object": obj, "s": s, "lam": lam, "z_c": sc.z_c, "cover0": sc.cover0, "obj_px_frac": sc.obj_px0,
                       **{k: m[k] for k in ("frame0_indep_maxabs", "frame0_indep_meanabs", "frame0_indep_frac_gt2",
                                            "frame0_indep_uint8_neq", "vis_change_frac")},
                       "stored_frame0_identical": bool(np.array_equal(A[0][0], Bt[0][0])),
                       "all_frames_maxabs": float(max(np.abs(a - b).max() for a, b in zip(A[2], Bt[2]))),
                       "all_frames_frac_gt2": float(np.mean([(np.abs(a - b).max(-1) > 2 / 255).mean() for a, b in zip(A[2], Bt[2])])),
                       "depth_cover_min": float(min(min((d > 0).mean() for d in A[1]), min((d > 0).mean() for d in Bt[1])))}
                # GT depth of the lam' twin at frame 0 follows the rule (interior pixels: same triangle as lam = 1)
                D1, Dl = A[1][0], Bt[1][0]
                same = (A[3][0] == Bt[3][0]) & (D1 > 0) & (Dl > 0)
                if lam >= 0:
                    pred = sc.z_c + lam * (D1 - sc.z_c)
                else:
                    z_o = m["geom_print"]["z_o"]
                    objpx = A[3][0] < sc.nfo
                    pred = np.where(objpx, z_o + lam * (D1 - z_o), D1)
                rel = np.abs(Dl[same] / pred[same] - 1)
                row["depth_rule_relerr_med"] = float(np.median(rel)); row["depth_rule_relerr_p99"] = float(np.percentile(rel, 99))
                # pose / depth consistency of each twin: frame-0 depth reprojected into frame 3 vs frame-3 GT depth
                for cls, T in (("scene", A), ("print", Bt)):
                    R, t = np.asarray(m["cams"][-1]["R_cw"]), np.asarray(m["cams"][-1]["t_cw"])
                    rr = pix_rays(sc.K); D0 = T[1][0]; ok = D0 > 0
                    Xk = (rr[ok] * D0[ok][:, None]) @ R.T + t
                    u = sc.K[0, 0] * Xk[:, 0] / Xk[:, 2] + sc.K[0, 2]; v = sc.K[1, 1] * Xk[:, 1] / Xk[:, 2] + sc.K[1, 2]
                    ui, vi = np.floor(u).astype(int), np.floor(v).astype(int)
                    inb = (ui >= 0) & (ui < RES) & (vi >= 0) & (vi < RES) & (Xk[:, 2] > 0)
                    dk = T[1][-1][vi[inb], ui[inb]]
                    e = np.abs(dk / Xk[inb, 2] - 1)
                    row[f"reproj_within_1pct_{cls}"] = float((e < 0.01).mean())
                    # photometric consistency (texture moves with the geometry): visible points, bilinear sample
                    vis = e < 0.01
                    I0 = T[2][0][ok][inb][vis]
                    Ik = bilinear(T[2][-1], u[inb][vis] - 0.5, v[inb][vis] - 0.5)
                    row[f"photo_err_{cls}"] = float(np.abs(Ik - I0).mean())
                u8 = lambda x: (np.clip(x, 0, 1) * 255).astype(np.uint8)
                if s > 0 and lam in (0.0, 1.0):
                    row["H_resid_print_px"] = h_resid(u8(Bt[2][0]), u8(Bt[2][-1]))[0]
                    row["H_resid_scene_px"] = h_resid(u8(A[2][0]), u8(A[2][-1]))[0]
                row["flow"] = [{"all_med": f["all"]["med"], "all_p90": f["all"]["p90"], "all_p99": f["all"]["p99"], "cov_p90": f["cov"]["p90"],
                                "obj_p90": f["obj"]["p90"]} for f in m["flow"]]
                res["pairs"].append(row)
                if oi < 2 and s == 0.32:
                    if lam == 1.0:
                        sheet_rows.append(np.concatenate([u8(x) for x in A[2]], 1))
                    else:
                        sheet_rows.append(np.concatenate([u8(x) for x in Bt[2]], 1))
        print(obj, "done", flush=True)
    if sheet_rows:
        sh = np.concatenate(sheet_rows, 0)
        cv2.imwrite(os.path.join(out, "relief_unit_sheet.jpg"), cv2.cvtColor(cv2.resize(sh, (sh.shape[1] // 2, sh.shape[0] // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 90])
    # summary
    P = res["pairs"]
    summ = {}
    for name, sel in (("lam>=0", [p for p in P if p["lam"] >= 0]), ("lam<0", [p for p in P if p["lam"] < 0])):
        summ[name] = {"n": len(sel), "frame0_indep_maxabs_max": max(p["frame0_indep_maxabs"] for p in sel),
                      "frame0_indep_uint8_neq_max": max(p["frame0_indep_uint8_neq"] for p in sel),
                      "vis_change_frac_max": max(p["vis_change_frac"] for p in sel),
                      "vis_change_frac_med": float(np.median([p["vis_change_frac"] for p in sel])),
                      "stored_frame0_identical_all": all(p["stored_frame0_identical"] for p in sel),
                      "s0_all_frames_maxabs_max": max(p["all_frames_maxabs"] for p in sel if p["s"] == 0),
                      "s0_all_frames_frac_gt2_max": max(p["all_frames_frac_gt2"] for p in sel if p["s"] == 0),
                      "frame0_indep_frac_gt2_max": max(p["frame0_indep_frac_gt2"] for p in sel),
                      "depth_rule_relerr_p99_max": max(p["depth_rule_relerr_p99"] for p in sel),
                      "reproj_within_1pct_min": min(min(p["reproj_within_1pct_scene"], p["reproj_within_1pct_print"]) for p in sel),
                      "photo_err_scene_med": float(np.median([p["photo_err_scene"] for p in sel])),
                      "photo_err_print_med": float(np.median([p["photo_err_print"] for p in sel])),
                      "depth_cover_min": min(p["depth_cover_min"] for p in sel)}
    hp = [p for p in P if p["lam"] == 0.0 and p["s"] > 0]
    summ["print_H_resid_px"] = {str(s): [p.get("H_resid_print_px") for p in hp if p["s"] == s] for s in (0.08, 0.32)}
    summ["scene_H_resid_px"] = {str(s): [p.get("H_resid_scene_px") for p in P if p["lam"] == 1.0 and p["s"] == s] for s in (0.08, 0.32)}
    summ["flow_p90_last_by_s_lam"] = {f"{p['s']}_{p['lam']:.2f}_{p['object'][:12]}": p["flow"][-1]["all_p90"] for p in P}
    dh = res["diag_hollow"]
    summ["hollow_vis_change"] = {mo: [round(d["vis_change_frac"], 4) for d in dh if d["mode"] == mo] for mo in ("global_full", "object_full", "visible_shell")}
    summ["hollow_object_px_frac"] = [round(d["object_px_frac"], 4) for d in dh if d["mode"] == "visible_shell"]
    res["summary"] = summ
    return res


# ----------------------------------------------------------------------------- object lists

def make_lists(assets, out, n_small=200, n_train=290):
    """Kept GSO models in the fetch order (crc32 of 'gso' + name): small = the first n_small (both splits; audit set),
    train = the next n_train train-split models (disjoint from small)."""
    kept = [json.loads(l) for l in open(os.path.join(assets, "manifest_gso.jsonl"))]
    kept = sorted((r["name"] for r in kept if r.get("kept")), key=lambda n: h32("gso" + n))
    small = kept[:n_small]
    train = [n for n in kept[n_small:] if split_of(n) == "train"][:n_train]
    os.makedirs(out, exist_ok=True)
    for name, lst in (("small", small), ("train", train)):
        open(os.path.join(out, f"objects_{name}.txt"), "w").write("\n".join(lst) + "\n")
    print(json.dumps({"kept": len(kept), "small": len(small), "small_val": sum(split_of(n) == "val" for n in small),
                      "train": len(train)}))


# ----------------------------------------------------------------------------- main

if __name__ == "__main__":
    import sys
    if "--make_lists" in sys.argv:                                     # relief_twins.py --make_lists <assets> <out dir>
        i = sys.argv.index("--make_lists")
        make_lists(sys.argv[i + 1], sys.argv[i + 2])
        raise SystemExit
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", required=True, help="fetch_relief_assets.py output")
    ap.add_argument("--objects", required=True, help="object list (one GSO name per line)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--n_test", type=int, default=6)
    ap.add_argument("--draws", type=int, default=2, help="lam' draws (= scene layouts) per object")
    ap.add_argument("--draw_mode", default="stratified", choices=["stratified", "uniform"],
                    help="stratified: draw 0 in {print, hollow}, draw 1 in {shallow, exaggerated}; uniform: any of the 4")
    ap.add_argument("--levels", default=",".join(str(x) for x in LEVELS))
    ap.add_argument("--set_name", default="small", help="seed namespace and index prefix")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    import nvdiffrast.torch as dr
    ctx = dr.RasterizeCudaContext()
    os.makedirs(a.out, exist_ok=True)
    objects = [l.strip() for l in open(a.objects) if l.strip()]
    texs = [json.loads(l) for l in open(os.path.join(a.assets, "manifest_polyhaven.jsonl"))]
    walls = {sp: sorted(t["id"] for t in texs if t.get("kept") and t["split"] == sp) for sp in ("train", "val")}
    if a.test:
        res = unit_tests(dr, ctx, a.assets, objects[:a.n_test], walls["train"] + walls["val"], a.out)
        print(json.dumps(res["summary"], indent=1, default=float))
        json.dump(res, open(os.path.join(a.out, "unit_tests_relief.json"), "w"), indent=1, default=float)
        raise SystemExit
    levels = [float(x) for x in a.levels.split(",")]
    k_sh, n_sh = (int(x) for x in a.shard.split("/"))
    idx_f = open(os.path.join(a.out, f"index_{k_sh}of{n_sh}.jsonl"), "a")
    log_f = open(os.path.join(a.out, f"skipped_{k_sh}of{n_sh}.jsonl"), "a")
    t0 = time.time(); n_made = n_skip = 0
    for obj in objects[k_sh::n_sh]:
        split = split_of(obj)
        cache = {"obj": load_object(a.assets, obj)}
        for dw in range(a.draws):
            rng = np.random.default_rng(h32(f"{a.set_name}/{obj}/{dw}"))
            which = (["print", "hollow"] if (dw + h32(obj)) % 2 == 0 else ["shallow", "exaggerated"]) if a.draw_mode == "stratified" else list(FAMILIES)
            fam, lam = draw_family(rng, which)
            sc, tid, lay = build_scene(dr, ctx, a.assets, obj, walls[split], rng, cache)
            cap = sc.lam_cap(lam)
            lam_drawn = lam
            if fam == "exaggerated":
                lam = float(min(lam, cap))
            if fam == "hollow":
                lam = -float(min(-lam, cap))
            if (fam == "exaggerated" and lam < 1.1) or (fam == "hollow" and lam > -0.2):
                log_f.write(json.dumps({"object": obj, "draw": dw, "family": fam, "lam_drawn": lam_drawn, "cap": cap, "reason": "cap"}) + "\n")
                n_skip += len(levels); continue
            base = {"family": fam, "object": obj, "split": split, "wall_tex": tid, "draw": dw, "lam_drawn": lam_drawn,
                    "lam_cap": cap if np.isfinite(cap) else None, "layout": lay, "obj_px_frac0": sc.obj_px0, "set": a.set_name}
            for s in levels:
                tag = f"s{s:.4f}/{obj}_{dw}"
                if os.path.exists(os.path.join(a.out, "print", tag, "meta.json")):
                    continue
                o, m = make_pair(sc, lam, s, seed=h32(f"{a.set_name}/{obj}/{dw}/{s}"))
                if m["vis_change_frac"] > VIS_MAX:
                    log_f.write(json.dumps({"tag": tag, "reason": "vis_change", "family": fam, "vis_change_frac": m["vis_change_frac"]}) + "\n")
                    n_skip += 1; continue
                cmin = min(m["depth_cover"] + m["depth_cover_scene"])
                if cmin < COVER_MIN:                                    # background plane does not fill a later frame
                    log_f.write(json.dumps({"tag": tag, "reason": "cover", "family": fam, "cover_min": cmin}) + "\n")
                    n_skip += 1; continue
                row = save_pair(o, m, a.out, tag, base)
                idx_f.write(json.dumps(row) + "\n"); idx_f.flush(); n_made += 1
            log_f.flush()
            del sc
        torch.cuda.empty_cache()
        print(obj, f"made={n_made} skipped={n_skip} {time.time() - t0:.0f}s", flush=True)
    print(f"DONE made={n_made} skipped={n_skip} seconds={time.time() - t0:.0f}")
