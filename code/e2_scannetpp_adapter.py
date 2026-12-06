"""E2 adapter: ScanNet++ iPhone recordings (primary) or 7-Scenes sequences (fallback) -> the trajectory
layout that gen_twins.py --type traj --real_depth reads (the same layout as rgbd_to_traj.py writes for TUM RGB-D / ETH3D):

  <out>/<name>/frame.XXXX.jpg     RGB, undistorted pinhole, JPEG quality 95
  <out>/<name>/frame.XXXX.z.npy   planar z in metres, float16, pixel-aligned with the JPEG at the SAME resolution, NaN = no depth
  <out>/<name>/cams.json          {"scene", "K" (3x3 of the written frames), "source", "undistorted", "frames": {fid: {"R_cw", "t_cw"
                                   (OpenCV camera-from-world), "valid_frac", "rgb_mean", "rgb_std", "z_med", "timestamp", "src_rgb"}}}

gen_twins warps RGB and depth with the same pixel map and one K (pixel-centre convention u = fx X/Z + cx - 0.5 as an index), filters
frames on rgb_mean > 20, rgb_std > 10, z_med > 0.5 m, valid_frac >= 0.4 (--min_valid 0.4) and picks frame pairs by camera-centre
distance relative to the median depth. Plan, choices and download list: ops/E2_PREREG_DRAFT.md, Appendices A (ScanNet++) and B
(7-Scenes). Freeze rules: ops/FREEZE_E2.md section 5 (this file must be finished, checked on data WITHOUT any model output, hashed and
copied to $S/freeze_e2/ before the first E2 model run).

ScanNet++ (per scene <raw>/<scene_id>/): iphone/rgb.mkv (1920x1440, 60 fps), iphone/colmap/{cameras,images,points3D}.txt (one OPENCV
camera; world-to-camera poses of the registered frames frame_XXXXXX.jpg = video frame index), scans/mesh_aligned_0.05.ply.
Depth D1 (planned): the mesh rendered with nvdiffrast at the undistorted pinhole K and the COLMAP pose (planar z).
7-Scenes (per sequence <raw>/<scene>/seq-XX/): frame-XXXXXX.{color,depth}.png (640x480; depth uint16 mm, 65535 invalid, NOT registered
to the RGB), frame-XXXXXX.pose.txt (4x4 camera-to-world of the depth camera, KinectFusion).

Three stages per scene list (prereg Appendix A steps 1-6; stage 1 CPU, stage 2 GPU because nvdiffrast rasterizes on CUDA, stage 3 CPU):
  e2_scannetpp_adapter.py scannetpp --stage frames  --raw <root> --scenes list.txt --out <traj_root> [--shard k/N]
      asset check (all assets non-zero), COLMAP model, registered frames decoded from rgb.mkv (cv2, presentation order; index
      cross-checked against the ffmpeg binary on one frame per scene), undistorted + resized, JPEG q 95, frames_src.json
  e2_scannetpp_adapter.py scannetpp --stage depth   --raw <root> --scenes list.txt --out <traj_root> [--shard k/N]
      depth D1 (mesh rendered with nvdiffrast at K_out and the COLMAP pose), pose / depth check per frame, cams.json
  e2_scannetpp_adapter.py scannetpp --stage summary --raw <root> --scenes list.txt --out <traj_root> --unit_root <dir>
      per-recording pass / fail (assets, index, pose / depth, >= 10 good frames, gen_twins --test criteria of FREEZE_E2 section 3)
Check outputs: <traj_root>/_adapter/<name>.{frames,depth}.json; summary <traj_root>/_adapter/summary.json, scenes_pass.txt.
COLMAP release note (found on the data, 28 Oct): images.txt has no 2D points and points3D.txt has empty tracks ("mean track length
0.0"), so the pose / depth check cannot use track length or per-image observations; it uses every 3D point with a one-sided
occlusion rule (check_pose_depth). 7-Scenes fallback: not implemented (not used: ScanNet++ access was granted).
"""
import argparse, json, os, shutil, subprocess, time
import numpy as np
import cv2

OUT_HW = (720, 960)            # half of 1440 x 1920 (prereg section 8)
NEAR, FAR = 0.05, 20.0         # ScanNet++ toolkit render.yml defaults (m)
ASSETS = ["iphone/rgb.mkv", "iphone/colmap/cameras.txt", "iphone/colmap/images.txt", "iphone/colmap/points3D.txt",
          "iphone/pose_intrinsic_imu.json", "iphone/nerfstudio/transforms.json", "scans/mesh_aligned_0.05.ply"]
# pose / depth check (prereg Appendix A step 5a, section 8): per recording, pooled over the counted projected points of all frames
CHK_TOL, CHK_MED_MAX, CHK_SHARE_MIN = 0.05, 0.02, 0.8


# ----------------------------------------------------------------------------- COLMAP text model (standard format)

def qvec_to_R(q):
    """COLMAP qvec (qw, qx, qy, qz) -> rotation matrix; images.txt stores world-to-camera, x_c = R X_w + t."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def read_colmap_iphone(colmap_dir):
    """-> K (3x3), dist (k1, k2, p1, p2), (h, w), {image name: (R_cw, t_cw, camera_id)} sorted by name.
    Expects exactly one camera of model OPENCV (ScanNet++ docs); anything else raises."""
    cams = {}
    for l in open(os.path.join(colmap_dir, "cameras.txt")):
        if l.startswith("#") or not l.strip():
            continue
        p = l.split()
        cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), np.array([float(x) for x in p[4:]]))
    assert len(cams) == 1, f"expected one camera, got {len(cams)}"
    model, w, h, prm = next(iter(cams.values()))
    assert model == "OPENCV", f"camera model {model}: only OPENCV is handled (ScanNet++ docs)"
    fx, fy, cx, cy, k1, k2, p1, p2 = prm
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    poses = {}
    lines = [l for l in open(os.path.join(colmap_dir, "images.txt")) if not l.startswith("#")]
    for l in lines[0::2]:                                     # image line; the next line holds its 2D points
        p = l.split()
        if len(p) < 10:
            continue
        q, t = np.array([float(x) for x in p[1:5]]), np.array([float(x) for x in p[5:8]])
        poses[p[9]] = (qvec_to_R(q), t, int(p[8]))
    return K, np.array([k1, k2, p1, p2]), (h, w), dict(sorted(poses.items()))


def read_points3d(colmap_dir, min_track=0):
    """points3D.txt -> xyz [n, 3] of points with track length >= min_track (for the pose / depth check). The ScanNet++ release ships
    empty tracks, so E2 uses min_track = 0 (every point)."""
    xyz = []
    for l in open(os.path.join(colmap_dir, "points3D.txt")):
        if l.startswith("#") or not l.strip():
            continue
        p = l.split()
        if (len(p) - 8) // 2 >= min_track:
            xyz.append([float(v) for v in p[1:4]])
    return np.array(xyz, np.float64).reshape(-1, 3)


# ----------------------------------------------------------------------------- image geometry

def undistort_resize_maps(K, dist, hw, out_hw):
    """Undistortion map at full resolution with the pinhole part of K kept (cv2.initUndistortRectifyMap(K, dist, None, K), as
    rgbd_to_traj.py --undistort), and the intrinsics of the frame after an INTER_AREA resize to out_hw (pixel-centre convention:
    every entry of K scales by the resize factor)."""
    h, w = hw
    maps = cv2.initUndistortRectifyMap(K, np.r_[dist, 0.0], None, K, (w, h), cv2.CV_32FC1)
    sy, sx = out_hw[0] / h, out_hw[1] / w
    assert abs(sx - sy) < 1e-9, "aspect ratio must be kept"
    K_out = K.copy(); K_out[0] *= sx; K_out[1] *= sy
    return maps, K_out


def undistort_rgb(img, maps, out_hw):
    und = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.resize(und, (out_hw[1], out_hw[0]), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- data-dependent parts

def check_assets(scene_dir):
    """All assets present with non-zero size (issue #214: large zips can arrive empty) -> list of missing / empty paths."""
    bad = []
    for a in ASSETS:
        f = os.path.join(scene_dir, a)
        if not os.path.isfile(f) or os.path.getsize(f) == 0:
            bad.append(a)
    return bad


def ffmpeg_frame(video_path, idx, hw):
    """Frame idx (0-based, presentation order) decoded by the ffmpeg binary (select filter), BGR uint8; None if no ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        return None
    out = subprocess.run([exe, "-v", "error", "-i", video_path, "-vf", f"select=eq(n\\,{idx})", "-vframes", "1", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(hw[0], hw[1], 3) if len(out) == hw[0] * hw[1] * 3 else None


def vidx(name):
    """COLMAP image name -> video frame index: frame_XXXXXX.jpg, or iphone/frame_XXXXXX.jpg (one scene of nvs_sem_val, 1ada7a0617)."""
    return int(os.path.basename(name)[6:12])


def extract_frames(video_path, frame_names, keep_raw=()):
    """Decode rgb.mkv sequentially with cv2 (FFMPEG backend, presentation order) and yield (video index, COLMAP name or None, BGR
    frame) for the registered frames (frame_XXXXXX.jpg -> video frame index XXXXXX) and for the extra indices keep_raw (used by the
    index cross-check against the ffmpeg binary)."""
    want = {vidx(n): n for n in frame_names}
    last = max(want)
    cap = cv2.VideoCapture(video_path)
    i = 0
    while i <= max(last, max(keep_raw) if keep_raw else 0):
        if i in want or i in keep_raw:
            ok, img = cap.read()
            if not ok:
                break
            yield i, want.get(i), img
        elif not cap.grab():
            break
        i += 1
    cap.release()


def load_mesh(ply_path):
    """scans/mesh_aligned_0.05.ply -> vertices [n, 3] float32 (laser-scan = COLMAP world frame, metres), faces [m, 3] int32 (plyfile)."""
    from plyfile import PlyData
    p = PlyData.read(ply_path)
    v = p["vertex"]
    verts = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    fi = p["face"].data["vertex_indices"]
    faces = np.stack(fi).astype(np.int32) if len(fi) else np.zeros((0, 3), np.int32)
    assert faces.shape[1] == 3, "triangle mesh expected"
    return verts, faces


def clip_matrix(K, R_cw, t_cw, hw, near=NEAR, far=FAR):
    """OpenCV camera -> nvdiffrast clip matrix for a rectangular image (stim_f1_print.look with separate width / height):
    x_ndc = 2u/W - 1, y_ndc = 2v/H - 1 with u, v continuous pixel coordinates (pixel i covers [i, i+1], centre i + 0.5, the
    convention of COLMAP and of gen_twins.warp_view); nvdiffrast writes NDC y = -1 to row 0, so rows follow image rows."""
    h, w = hw
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    P = np.array([[2 * fx / w, 0, 2 * cx / w - 1, 0],
                  [0, 2 * fy / h, 2 * cy / h - 1, 0],
                  [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)],
                  [0, 0, 1, 0]], np.float64)
    T = np.eye(4); T[:3, :3] = R_cw; T[:3, 3] = t_cw
    return (P @ T).astype(np.float32)


class DepthRenderer:
    """Depth D1: planar z of the mesh (camera-frame vertex z interpolated per pixel, perspective-correct), NaN where no triangle or z
    outside [NEAR, FAR]. One mesh on the GPU, one rasterization per frame, no supersampling (prereg Appendix A: depth rendered
    directly at 960 x 720 with K / 2)."""

    def __init__(self, verts, faces):
        import torch
        import nvdiffrast.torch as dr
        self.torch, self.dr = torch, dr
        self.ctx = dr.RasterizeCudaContext()
        self.v = torch.from_numpy(verts).float().cuda()
        self.vh = torch.cat([self.v, torch.ones_like(self.v[:, :1])], 1)
        self.tri = torch.from_numpy(faces).int().cuda().contiguous()

    def render(self, K, R_cw, t_cw, hw):
        torch = self.torch
        M = torch.from_numpy(clip_matrix(K, R_cw, t_cw, hw)).cuda()
        clip = (self.vh @ M.T)[None].contiguous()
        rast, _ = self.dr.rasterize(self.ctx, clip, self.tri, resolution=[hw[0], hw[1]])
        T = torch.from_numpy(np.r_[np.c_[R_cw, t_cw], [[0, 0, 0, 1]]].astype(np.float32)).cuda()
        zc = (self.vh @ T.T)[:, 2:3][None].contiguous()
        z, _ = self.dr.interpolate(zc, rast, self.tri)
        z = z[0, ..., 0].cpu().numpy().astype(np.float32)
        cov = rast[0, ..., 3].cpu().numpy() > 0
        z[~cov | (z < NEAR) | (z > FAR)] = np.nan
        return z


def check_pose_depth(z, K, R_cw, t_cw, xyz, tol=CHK_TOL):
    """Pose / depth consistency of one frame: project the COLMAP 3D points into the frame and compare their camera z with the rendered
    depth at the nearest pixel, r = z_render / z_point. The release has no tracks (no per-image observations), so occluded points
    cannot be removed by visibility: a point with r < 1 - tol lies behind the rendered surface (occluded, or a misfit that cannot be told
    apart) and is set aside; every other point counts, including points floating in front of the surface (r > 1 + tol), which are
    errors under any pose. Returns (n counted, n occluded, |r - 1| of the counted points)."""
    Xc = xyz @ R_cw.T + t_cw
    ok = (Xc[:, 2] > NEAR) & (Xc[:, 2] < FAR)
    u = K[0, 0] * Xc[ok, 0] / Xc[ok, 2] + K[0, 2] - 0.5
    v = K[1, 1] * Xc[ok, 1] / Xc[ok, 2] + K[1, 2] - 0.5
    h, w = z.shape
    inb = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    zr = z[np.round(v[inb]).astype(int), np.round(u[inb]).astype(int)].astype(np.float64)
    zp = Xc[ok][inb, 2]
    m = np.isfinite(zr)
    r = zr[m] / zp[m]
    occ = r < 1 - tol
    return int((~occ).sum()), int(occ.sum()), np.abs(r[~occ] - 1)


def path_length(poses):
    C = np.array([-R.T @ t for R, t, _ in poses.values()])
    return float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()) if len(C) > 1 else 0.0


# ----------------------------------------------------------------------------- writer (same fields as rgbd_to_traj.py)

def write_frame(d, fid, rgb_bgr, z, R_cw, t_cw, timestamp, src_rgb):
    """Write one frame and return its cams.json entry (rgbd_to_traj.py field set)."""
    z = z.astype(np.float32).copy(); z[~np.isfinite(z) | (z <= 0)] = np.nan
    cv2.imwrite(os.path.join(d, f"frame.{fid:04d}.jpg"), rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    np.save(os.path.join(d, f"frame.{fid:04d}.z.npy"), z.astype(np.float16))
    return {"R_cw": np.asarray(R_cw).tolist(), "t_cw": np.asarray(t_cw).tolist(), "valid_frac": float(np.isfinite(z).mean()),
            "rgb_mean": float(rgb_bgr.mean()), "rgb_std": float(rgb_bgr.std()),
            "z_med": float(np.nanmedian(z)) if np.isfinite(z).any() else 0.0, "timestamp": float(timestamp), "src_rgb": src_rgb}


def stage_frames(scene_dir, out, name, out_hw=OUT_HW):
    """Stage 1 (CPU): asset check, COLMAP model, registered frames -> undistorted, resized JPEGs + frames_src.json (pose, rgb stats).
    Frame ids 0..n-1 follow the video index order. The JPEG is written here; rgb stats are taken from the image before compression
    (as rgbd_to_traj.py)."""
    ad = os.path.join(out, "_adapter"); os.makedirs(ad, exist_ok=True)
    rep = {"scene": name, "assets_bad": check_assets(scene_dir)}
    if rep["assets_bad"]:
        json.dump(rep, open(os.path.join(ad, f"{name}.frames.json"), "w"), indent=1); return rep
    cdir = os.path.join(scene_dir, "iphone", "colmap")
    K, dist, hw, poses = read_colmap_iphone(cdir)
    poses = dict(sorted(poses.items(), key=lambda kv: vidx(kv[0])))
    maps, K_out = undistort_resize_maps(K, dist, hw, out_hw)
    ns = json.load(open(os.path.join(scene_dir, "iphone", "nerfstudio", "transforms.json")))
    rep["K_dist_equal_nerfstudio"] = bool(np.allclose([ns["fl_x"], ns["fl_y"], ns["cx"], ns["cy"], ns["k1"], ns["k2"], ns["p1"], ns["p2"]],
                                                      [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist], rtol=0, atol=1e-9))
    n_json = len(json.load(open(os.path.join(scene_dir, "iphone", "pose_intrinsic_imu.json"))))
    names = list(poses)
    idx = sorted(vidx(n) for n in names)
    mid = idx[len(idx) // 2]
    d = os.path.join(out, name); os.makedirs(d, exist_ok=True)
    video = os.path.join(scene_dir, "iphone", "rgb.mkv")
    frames, raw, fid = {}, {}, 0
    t0 = time.time()
    for i, nm, img in extract_frames(video, names, keep_raw=(mid - 1, mid, mid + 1)):
        if i in (mid - 1, mid, mid + 1):
            raw[i] = img
        if nm is None:
            continue
        assert img.shape[:2] == hw, (img.shape, hw)
        rgb = undistort_rgb(img, maps, out_hw)
        R, t, _ = poses[nm]
        cv2.imwrite(os.path.join(d, f"frame.{fid:04d}.jpg"), rgb, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frames[fid] = {"R_cw": R.tolist(), "t_cw": t.tolist(), "rgb_mean": float(rgb.mean()), "rgb_std": float(rgb.std()),
                       "timestamp": i / 60.0, "src_rgb": nm}
        fid += 1
    rep.update({"n_registered": len(names), "n_written": len(frames), "video_frames_json": n_json, "last_index": idx[-1],
                "index_step_median": float(np.median(np.diff(idx))) if len(idx) > 1 else None, "decode_s": round(time.time() - t0, 1),
                "path_length_m": path_length(poses)})
    rep["frames_per_m"] = rep["n_registered"] / max(rep["path_length_m"], 1e-9)
    # index cross-check: the ffmpeg binary's frame `mid` must match cv2's decode of `mid` better than of mid - 1 / mid + 1
    ff = ffmpeg_frame(video, mid, hw)
    if ff is None:
        rep["index_check"] = None
    else:
        dif = {k: float(np.abs(ff.astype(np.float32) - raw[k].astype(np.float32)).mean()) for k in sorted(raw)}
        rep["index_check"] = {"mid": mid, "mean_abs_diff": dif, "pass": min(dif, key=dif.get) == mid and dif[mid] < 3.0}
    json.dump({"scene": name, "K": K_out.tolist(), "source": os.path.abspath(scene_dir), "undistorted": True, "frames": frames},
              open(os.path.join(d, "frames_src.json"), "w"))
    json.dump(rep, open(os.path.join(ad, f"{name}.frames.json"), "w"), indent=1)
    return rep


def stage_depth(scene_dir, out, name, out_hw=OUT_HW):
    """Stage 2 (GPU): depth D1 per written frame, pose / depth check, cams.json (written last: gen_twins only sees finished scenes)."""
    ad = os.path.join(out, "_adapter")
    d = os.path.join(out, name)
    src = json.load(open(os.path.join(d, "frames_src.json")))
    K_out = np.asarray(src["K"])
    t0 = time.time()
    verts, faces = load_mesh(os.path.join(scene_dir, "scans", "mesh_aligned_0.05.ply"))
    xyz = read_points3d(os.path.join(scene_dir, "iphone", "colmap"))
    rnd = DepthRenderer(verts, faces)
    cams, rows, errs = {}, [], []
    n_occ_all = 0
    for k in sorted(src["frames"], key=int):
        f = src["frames"][k]
        R, t = np.asarray(f["R_cw"]), np.asarray(f["t_cw"])
        z = rnd.render(K_out, R, t, out_hw)
        n, n_occ, e = check_pose_depth(z, K_out, R, t, xyz)
        errs.append(e); n_occ_all += n_occ
        rows.append({"fid": int(k), "n": n, "n_occ": n_occ, "med": float(np.median(e)) if n else None,
                     "share": float((e <= CHK_TOL).mean()) if n else None, "valid_frac": float(np.isfinite(z).mean())})
        np.save(os.path.join(d, f"frame.{int(k):04d}.z.npy"), z.astype(np.float16))
        zz = z.astype(np.float16).astype(np.float32)                               # stats of the stored depth (as write_frame)
        cams[k] = {"R_cw": f["R_cw"], "t_cw": f["t_cw"], "valid_frac": float(np.isfinite(zz).mean()), "rgb_mean": f["rgb_mean"],
                   "rgb_std": f["rgb_std"], "z_med": float(np.nanmedian(zz)) if np.isfinite(zz).any() else 0.0,
                   "timestamp": f["timestamp"], "src_rgb": f["src_rgb"]}
    e = np.concatenate(errs) if errs else np.zeros(0)
    rep = {"scene": name, "n_frames": len(cams), "n_mesh_verts": int(len(verts)), "n_mesh_faces": int(len(faces)),
           "n_points3d": int(len(xyz)), "check_n": int(len(e)), "check_n_occluded": int(n_occ_all),
           "check_median": float(np.median(e)) if len(e) else None, "check_share_within": float((e <= CHK_TOL).mean()) if len(e) else None,
           "valid_frac_median": float(np.median([r["valid_frac"] for r in rows])) if rows else None,
           "n_good_frames": int(sum(c["rgb_mean"] > 20 and c["rgb_std"] > 10 and c["z_med"] > 0.5 and c["valid_frac"] >= 0.4
                                    for c in cams.values())),
           "seconds": round(time.time() - t0, 1), "frames": rows}
    rep["check_pass"] = bool(len(e) and rep["check_median"] <= CHK_MED_MAX and rep["check_share_within"] >= CHK_SHARE_MIN)
    json.dump(rep, open(os.path.join(ad, f"{name}.depth.json"), "w"), indent=1)
    json.dump({"scene": name, "K": src["K"], "source": src["source"], "undistorted": True, "frames": cams},
              open(os.path.join(d, "cams.json"), "w"))
    return {k: v for k, v in rep.items() if k != "frames"}


def unit_pass(path):
    """gen_twins --test criteria of OOD v2 (FREEZE_E2 section 3): frame-0 max|diff| = 0 for every made pair, all frames identical at
    s = 0, print GT plane error < 1e-3, scene reprojection share within 2 % >= 0.7 at s = 0 and at s = 0.02 when made.
    -> (pass, reason)."""
    if not os.path.exists(path):
        return False, "no unit test output"
    rows = json.load(open(path))["pairs"]
    made = [r for r in rows if r.get("made")]
    if not rows:
        return False, "unit test skipped the recording (< 10 good frames)"
    s0 = [r for r in made if r["s"] == 0.0]
    if not s0:
        return False, "s = 0 pair not made"
    if any(r["frame0_maxabs_uint8"] != 0 for r in made):
        return False, "frame 0 differs between classes"
    if any(r["all_frames_maxabs_uint8"] != 0 for r in s0):
        return False, "s = 0 classes not identical"
    if any(r["print_gt_plane_rel_err_max"] >= 1e-3 for r in made):
        return False, "print GT plane error >= 1e-3"
    for r in made:
        if r["s"] in (0.0, 0.02) and not (r["scene_reproj_frac_within_2pct"] is not None and r["scene_reproj_frac_within_2pct"] >= 0.7):
            return False, f"scene reprojection share < 0.7 at s = {r['s']}"
    return True, ""


def stage_summary(raw, out, scene_ids, unit_root):
    """Stage 3 (CPU): per-recording pass / fail in the prereg order of criteria; writes summary.json and scenes_pass.txt."""
    ad = os.path.join(out, "_adapter")
    res, passing = [], []
    for sid in scene_ids:
        name = f"spp-{sid}"
        r = {"scene": name}
        fp, dp = os.path.join(ad, f"{name}.frames.json"), os.path.join(ad, f"{name}.depth.json")
        fr = json.load(open(fp)) if os.path.exists(fp) else None
        de = json.load(open(dp)) if os.path.exists(dp) else None
        if de is not None:
            de = {k: v for k, v in de.items() if k != "frames"}
        r["frames"], r["depth"] = fr, de
        if fr is None:
            r["fail"] = "not converted"
        elif fr["assets_bad"]:
            r["fail"] = "assets missing or empty: " + ", ".join(fr["assets_bad"])
        elif not fr.get("K_dist_equal_nerfstudio"):
            r["fail"] = "COLMAP K / distortion differ from nerfstudio transforms.json"
        elif fr["n_written"] != fr["n_registered"]:
            r["fail"] = "registered frames missing from the video"
        elif fr["video_frames_json"] <= fr["last_index"] or not (fr["index_check"] and fr["index_check"]["pass"]):
            r["fail"] = "frame index check failed"
        elif de is None:
            r["fail"] = "no depth"
        elif not de["check_pass"]:
            r["fail"] = "pose / depth check failed"
        elif de["n_good_frames"] < 10:
            r["fail"] = "< 10 good frames"
        else:
            ok, why = unit_pass(os.path.join(unit_root, name, "unit_tests_traj.json"))
            r["fail"] = "" if ok else "unit test: " + why
        if not r["fail"]:
            passing.append(name)
        res.append(r)
    json.dump({"n": len(res), "n_pass": len(passing), "recordings": res}, open(os.path.join(ad, "summary.json"), "w"), indent=1)
    open(os.path.join(ad, "scenes_pass.txt"), "w").write("".join(n + "\n" for n in passing))
    return {"n": len(res), "n_pass": len(passing), "fail": {r["scene"]: r["fail"] for r in res if r["fail"]}}


def convert_7scenes(seq_dir, out, name, check_only=False):
    """Fallback (prereg Appendix B). TODO: (1) depth -> RGB registration with the fixed calibration of visloc_pseudo_gt_limitations
    setup_7scenes.py (depth f 585, RGB f 525, centres (320, 240), fixed depth-to-RGB extrinsic) WITH a z-buffer (nearest depth per RGB
    pixel), 65535 / 0 -> NaN; (2) pose.txt (camera-to-world, depth camera) -> RGB camera with the same extrinsic, then R_cw, t_cw;
    (3) K = (525, 525, 320, 240), no undistortion (none published); (4) write with write_frame, name 7s-<scene>-seqNN; (5) gen_twins
    --test decides whether the pose direction is right (scene reprojection share)."""
    raise NotImplementedError


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["scannetpp", "7scenes"])
    ap.add_argument("--stage", choices=["frames", "depth", "summary"], default="frames")
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", help="scannetpp: scene ids, one per line"); ap.add_argument("--seqs", help="7scenes: <scene>/seq-XX")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th scene starting at k")
    ap.add_argument("--unit_root", help="summary: directory with <name>/unit_tests_traj.json (gen_twins --test per recording)")
    ap.add_argument("--out_hw", default=f"{OUT_HW[0]},{OUT_HW[1]}")
    a = ap.parse_args()
    hw = tuple(int(x) for x in a.out_hw.split(","))
    if a.dataset == "7scenes":
        raise SystemExit("7-Scenes fallback not implemented (not used)")
    sids = [l.strip() for l in open(a.scenes) if l.strip()]
    if a.stage == "summary":
        print(json.dumps(stage_summary(a.raw, a.out, sids, a.unit_root), indent=1)); raise SystemExit
    k_sh, n_sh = (int(x) for x in a.shard.split("/"))
    fn = stage_frames if a.stage == "frames" else stage_depth
    for sid in sids[k_sh::n_sh]:
        r = fn(os.path.join(a.raw, sid), a.out, f"spp-{sid}", hw)
        print(sid, json.dumps(r), flush=True)
