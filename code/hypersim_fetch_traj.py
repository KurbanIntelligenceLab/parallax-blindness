"""Fetch whole camera trajectories (cam_00) of Hypersim scenes with HTTP range requests: tonemapped
colour, planar depth and camera poses, for trajectory twins and replay data (T2).

Per scene, written to <out>/<scene>/:
  frame.XXXX.jpg        the tonemapped preview, bytes as stored in the zip (1024x768)
  frame.XXXX.z.npy      planar depth z in metres (float16; Euclidean distance / ray norm, as in
                        hypersim_fetch.py); non-finite values kept as NaN
  cams.json             K (pixels), meters_per_asset_unit, and per frame id the OpenCV
                        camera-from-world pose R_cw, t_cw in metres
Hypersim's camera frame is x right, y up, z backward (camera looks along -z); OpenCV is x right,
y down, z forward, so R_wc(OpenCV) = R_wc(Hypersim) @ diag(1, -1, -1).
Standard scenes only (1024x768, 60 deg horizontal FoV, no lens shift; list made from
metadata_camera_parameters.csv). Hypersim (Roberts et al., ICCV 2021), CC BY-SA 3.0.
"""
import argparse, csv, io, json, os, re
import numpy as np

URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{}.zip"


def camera_from_metadata(row, W=1024, H=768):
    """Hypersim camera (metadata_camera_parameters.csv row) -> OpenCV K and a rotation R_k.
    A ray in Hypersim camera space (x right, y up, looking along -z) is M_cam_from_uv @ [u, v, 1] with
    u = 2c_x/W - 1, v = 1 - 2c_y/H (c = continuous pixel coordinate, pixel centre = index + 0.5).
    In OpenCV axes the ray is P @ [c_x, c_y, 1] with P = diag(1, -1, -1) M A. Many scenes use tilt-shift
    cameras (third row of M not [0, 0, -1]); any such camera is a pinhole camera whose image plane is
    rotated: P^-1 = K R_k (RQ decomposition), so in the rotated camera frame (ray' = R_k ray) the
    intrinsics are the upper-triangular K. Returns K (skew kept separately), R_k, relative skew."""
    from scipy.linalg import rq
    M = np.array([[float(row[f"M_cam_from_uv_{i}{j}"]) for j in range(3)] for i in range(3)])
    A = np.array([[2.0 / W, 0, -1.0], [0, -2.0 / H, 1.0], [0, 0, 1.0]])
    P = np.diag([1.0, -1.0, -1.0]) @ M @ A
    K, Rk = rq(np.linalg.inv(P))
    D = np.diag(np.sign(np.diag(K)))                                 # positive diagonal
    K, Rk = K @ D, D @ Rk
    if np.linalg.det(Rk) < 0:
        raise ValueError("improper rotation from RQ")
    K = K / K[2, 2]
    return K, Rk, float(K[0, 1] / K[0, 0])


def fetch_scene(scene, out, max_frames=100, cam_row=None):
    from remotezip import RemoteZip
    import h5py, cv2
    d =os.path.join(out, scene)
    if os.path.exists(os.path.join(d, "cams.json")):
        return -1
    os.makedirs(d, exist_ok=True)
    with RemoteZip(URL.format(scene)) as z:
        names = set(z.namelist())
        pre = f"{scene}/"
        meta = z.read(pre + "_detail/metadata_scene.csv").decode()
        mpau = float(next(r for r in csv.reader(io.StringIO(meta)) if r and r[0] == "meters_per_asset_unit")[1])
        with h5py.File(io.BytesIO(z.read(pre + "_detail/cam_00/camera_keyframe_positions.hdf5")), "r") as h:
            pos = np.asarray(h["dataset"], np.float64) * mpau
        with h5py.File(io.BytesIO(z.read(pre + "_detail/cam_00/camera_keyframe_orientations.hdf5")), "r") as h:
            ori = np.asarray(h["dataset"], np.float64)            # [N,3,3] camera-to-world, Hypersim axes
        with h5py.File(io.BytesIO(z.read(pre + "_detail/cam_00/camera_keyframe_frame_indices.hdf5")), "r") as h:
            kf = {int(x): k for k, x in enumerate(np.asarray(h["dataset"]).ravel())}   # frame id -> keyframe row
        cols = sorted(n for n in names if re.search(r"scene_cam_00_final_preview/frame\.\d+\.tonemap\.jpg$", n))
        W, H = 1024, 768
        if cam_row is None:                                          # standard scenes (60 deg, no shift)
            f = (W / 2) / np.tan(np.radians(60) / 2)
            Kc, Rk, skew = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]]), np.eye(3), 0.0
        else:
            Kc, Rk, skew = camera_from_metadata(cam_row, W, H)
        uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        Ki = np.linalg.inv(Kc)
        rays = np.stack([uu, vv, np.ones_like(uu)], -1) @ Ki.T       # z = 1 in the (rotated) camera frame
        norm = np.linalg.norm(rays, axis=-1)
        cams = {}
        for c in cols[:max_frames]:
            fid = int(re.search(r"frame\.(\d+)\.", c).group(1))
            dname = c.replace("final_preview", "geometry_hdf5").replace(f"frame.{fid:04d}.tonemap.jpg", f"frame.{fid:04d}.depth_meters.hdf5")
            if dname not in names or fid not in kf:
                continue
            k = kf[fid]
            with h5py.File(io.BytesIO(z.read(dname)), "r") as h:
                dist = np.asarray(h["dataset"], np.float32)
            if dist.shape != (H, W):
                continue
            jpg = z.read(c)
            open(os.path.join(d, f"frame.{fid:04d}.jpg"), "wb").write(jpg)
            zp = dist / norm
            np.save(os.path.join(d, f"frame.{fid:04d}.z.npy"), zp.astype(np.float16))
            rgb = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            R_wc = ori[k] @ np.diag([1.0, -1.0, -1.0])
            R_cw = Rk @ R_wc.T                                       # rotated camera frame (identity for standard scenes)
            # some scenes have black previews or a camera inside an object (e.g. ai_003_001):
            # keep the stats so that generators can filter (rgb_mean, z_med)
            cams[fid] = {"R_cw": R_cw.tolist(), "t_cw": (-R_cw @ pos[k]).tolist(),
                         "valid_frac": float(np.isfinite(dist).mean()), "rgb_mean": float(rgb.mean()),
                         "rgb_std": float(rgb.std()), "z_med": float(np.nanmedian(zp))}
    Kout = Kc.copy(); Kout[0, 1] = 0.0                               # skew dropped (reported; < 1e-3 relative)
    json.dump({"scene": scene, "K": Kout.tolist(), "K_skew_rel": skew, "R_k": Rk.tolist(), "meters_per_asset_unit": mpau,
               "frames": cams}, open(os.path.join(d, "cams.json"), "w"))
    return len(cams)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max_frames", type=int, default=100)
    ap.add_argument("--cam_csv", default=None, help="metadata_camera_parameters.csv: use each scene's own camera (tilt-shift etc.)")
    a = ap.parse_args()
    from concurrent.futures import ThreadPoolExecutor
    scenes = [l.strip() for l in open(a.scenes) if l.strip()]
    cam_rows = {r["scene_name"]: r for r in csv.DictReader(open(a.cam_csv))} if a.cam_csv else {}

    def job(s, tries=4):
        import time
        for t in range(tries):                       # the CDN drops some TLS connections under load
            try:
                return s, fetch_scene(s, a.out, a.max_frames, cam_rows.get(s))
            except Exception as e:
                err = f"ERR {type(e).__name__}: {str(e)[:200]}"
                time.sleep(10 * (t + 1))
        return s, err
    total = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for s, n in ex.map(job, scenes):
            print(s, n, flush=True)
            total += n if isinstance(n, int) and n > 0 else 0
    print("frames:", total)
