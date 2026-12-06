"""ETH3D high-res multi-view training set -> undistorted images + ground truth for the non-regression eval.

Follows the ETH3D preprocessing of the pi3 evaluation code (github.com/yyfz/Pi3, branch `evaluation`,
datasets/preprocess/prepare_eth3d.py and datasets/eth3d.py), so that our numbers are comparable to the
pi3 paper's ETH3D table:
  * input: distorted DSLR JPGs + dslr_calibration_jpg (COLMAP THIN_PRISM_FISHEYE) from
    multi_view_training_dslr_jpg.7z, and the per-scene GT depth maps <scene>_dslr_depth.7z
    (float32, row-major, full resolution, inf = no GT);
  * image: cv2.fisheye undistortion with k1..k4 only (p1, p2, sx1, sy1 ignored, as in pi3), new K = old K,
    saved as JPEG (PIL default quality, as in pi3);
  * depth: every valid distorted pixel is lifted with cv2.fisheye.undistortPoints * depth and re-projected
    with K, rounded to the nearest pixel (sparse undistorted depth map, last write wins);
  * GT at the eval resolution: depth resized with cv2 INTER_NEAREST to width 518 and height
    round(H*518/W/14)*14 (6048x4032 -> 518x350); intrinsics scaled with pi3's rule (pixel-centre shift, one
    scale = max of the two axis scales); world-to-camera extrinsics from images.txt.
Only the eval-resolution GT is stored (one npz per scene); the full-resolution sparse depth is not kept.
A z-depth check compares the GT depth at COLMAP keypoints with the z of their 3D points (points3D.txt).
"""
import argparse, glob, json, os, shutil, subprocess, time
import numpy as np
import cv2
from PIL import Image

SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes",
          "playground", "relief", "relief_2", "terrace", "terrains"]
EVAL_W = 518


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cameras_txt(path):
    cams = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cid, model, w, h = int(p[0]), p[1], int(p[2]), int(p[3])
        prm = np.array(list(map(float, p[4:])))
        assert model == "THIN_PRISM_FISHEYE", model     # the only model in dslr_calibration_jpg
        K = np.array([[prm[0], 0, prm[2]], [0, prm[1], prm[3]], [0, 0, 1]])
        # fx fy cx cy k1 k2 p1 p2 k3 k4 sx1 sy1 -> cv2.fisheye D = (k1, k2, k3, k4), as in pi3
        cams[cid] = {"K": K, "D": np.array([prm[4], prm[5], prm[8], prm[9]]), "params": prm.tolist(), "w": w, "h": h}
    return cams


def read_images_txt(path):
    """COLMAP images.txt -> {name: {R, t (world-to-camera), camera_id, xys, p3d_ids}}."""
    lines = [l for l in open(path) if not l.startswith("#")]
    out = {}
    for i in range(0, len(lines) - 1, 2):
        p = lines[i].split()
        if not p:
            continue
        q, t, cid, name = np.array(list(map(float, p[1:5]))), np.array(list(map(float, p[5:8]))), int(p[8]), p[9]
        obs = np.array(list(map(float, lines[i + 1].split())), dtype=np.float64).reshape(-1, 3)
        out[name] = {"image_id": int(p[0]), "R": qvec2rotmat(q), "t": t, "camera_id": cid,
                     "xys": obs[:, :2], "p3d": obs[:, 2].astype(np.int64)}
    return out


def read_points3d_txt(path):
    pts = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        pts[int(p[0])] = np.array(list(map(float, p[1:4])))
    return pts


def resize_depth_and_K(depth, K, out_w=EVAL_W):
    """pi3 datasets/utils/cropping.py resize_image_depth_and_intrinsic (depth part, pixel_center=True)."""
    in_res = np.array(depth.shape[::-1], dtype=np.float32)                                   # (W, H)
    out_res = np.array([out_w, round(in_res[1] * (out_w / in_res[0]) / 14) * 14])
    d = cv2.resize(depth, tuple(int(v) for v in out_res), interpolation=cv2.INTER_NEAREST)
    K = K.copy()
    K[0, 2] += 0.5; K[1, 2] += 0.5
    K[:2, :] *= np.max(out_res / in_res)
    K[0, 2] -= 0.5; K[1, 2] -= 0.5
    return d, K


def undistort_one(rgb, depth, K, D, norm_cache):
    """pi3 prepare_eth3d.py: fisheye undistortion of the image and forward-splatting of the depth."""
    h, w = rgb.shape[:2]
    m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K.copy(), (w, h), cv2.CV_16SC2)
    rgb_u = cv2.remap(rgb, m1, m2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    key = (w, h, tuple(K.ravel()), tuple(D))
    if key not in norm_cache:
        v, u = np.indices((h, w))
        pix = np.stack([u.ravel(), v.ravel()], -1).astype(np.float32).reshape(-1, 1, 2)
        norm_cache.clear()
        norm_cache[key] = cv2.fisheye.undistortPoints(pix, K, D).reshape(-1, 2)
    nrm = norm_cache[key]
    dv = depth.ravel()
    ok = (dv > 0) & np.isfinite(dv)
    X, Y, Z = nrm[ok, 0] * dv[ok], nrm[ok, 1] * dv[ok], dv[ok]
    un = np.round(X * K[0, 0] / Z + K[0, 2]).astype(int)
    vn = np.round(Y * K[1, 1] / Z + K[1, 2]).astype(int)
    inb = (un >= 0) & (un < w) & (vn >= 0) & (vn < h)
    du = np.zeros((h, w), np.float32)
    du[vn[inb], un[inb]] = Z[inb]
    return rgb_u, du


def zdepth_check(depth, img, pts3d, n_max=2000):
    """Median ratio of the GT depth at COLMAP keypoints to the keypoint's camera z (1 = z-depth) and range."""
    sel = img["p3d"] >= 0
    xy, ids = img["xys"][sel][:n_max], img["p3d"][sel][:n_max]
    if len(ids) == 0:
        return None
    X = np.stack([pts3d[i] for i in ids])
    Xc = X @ img["R"].T + img["t"]
    u, v = np.floor(xy[:, 0]).astype(int), np.floor(xy[:, 1]).astype(int)
    h, w = depth.shape
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    d = depth[v[ok], u[ok]]
    good = np.isfinite(d) & (d > 0)
    if good.sum() < 10:
        return None
    zc, rc = Xc[ok][good, 2], np.linalg.norm(Xc[ok][good], axis=1)
    return {"n": int(good.sum()), "med_ratio_z": float(np.median(d[good] / zc)), "med_ratio_range": float(np.median(d[good] / rc)),
            "frac_within_1pct_z": float(np.mean(np.abs(d[good] / zc - 1) < 0.01))}


def prep_scene(scene, raw, out, archives, keep_raw_depth=False):
    t0 = time.time()
    sd = os.path.join(raw, scene)
    tmp = os.path.join(out, "_tmp_depth", scene)
    if not glob.glob(os.path.join(sd, "ground_truth_depth", "dslr_images", "*.JPG")):
        os.makedirs(tmp, exist_ok=True)
        subprocess.run(["7z", "x", "-y", f"-o{tmp}", os.path.join(archives, f"{scene}_dslr_depth.7z")],
                       check=True, stdout=subprocess.DEVNULL)
        dep_dir = os.path.join(tmp, scene, "ground_truth_depth", "dslr_images")
    else:
        dep_dir = os.path.join(sd, "ground_truth_depth", "dslr_images")
    cams = read_cameras_txt(os.path.join(sd, "dslr_calibration_jpg", "cameras.txt"))
    imgs = read_images_txt(os.path.join(sd, "dslr_calibration_jpg", "images.txt"))
    pts3d = read_points3d_txt(os.path.join(sd, "dslr_calibration_jpg", "points3D.txt"))
    img_out = os.path.join(out, scene, "images", "custom_undistorted")
    os.makedirs(img_out, exist_ok=True)
    names = sorted(os.path.basename(n) for n in imgs)               # pi3 ETH3D: sorted file names
    by_base = {os.path.basename(n): n for n in imgs}
    cache, depths, Ks, Es, checks = {}, [], [], [], []
    for b in names:
        meta = imgs[by_base[b]]
        cam = cams[meta["camera_id"]]
        rgb = np.array(Image.open(os.path.join(sd, "images", by_base[b])))
        h, w = rgb.shape[:2]
        assert (w, h) == (cam["w"], cam["h"]), (b, w, h, cam["w"], cam["h"])
        depth = np.fromfile(os.path.join(dep_dir, b), dtype=np.float32).reshape(h, w)
        if len(checks) < 5:
            c = zdepth_check(depth, meta, pts3d)
            if c:
                checks.append(dict(c, image=b))
        rgb_u, du = undistort_one(rgb, depth, cam["K"].astype(np.float32), cam["D"], cache)
        Image.fromarray(rgb_u).save(os.path.join(img_out, b))
        du[~np.isfinite(du)] = -1
        d518, K518 = resize_depth_and_K(du, cam["K"].astype(np.float32))
        E = np.eye(4); E[:3, :3] = meta["R"]; E[:3, 3] = meta["t"]
        depths.append(d518.astype(np.float32)); Ks.append(K518); Es.append(E)
    np.savez_compressed(os.path.join(out, scene, "gt_eval518.npz"), names=np.array(names), depth=np.stack(depths),
                        K=np.stack(Ks), extrinsics_w2c=np.stack(Es), full_size=np.array([w, h]))
    if os.path.isdir(tmp) and not keep_raw_depth:
        shutil.rmtree(tmp)
    info = {"scene": scene, "n_images": len(names), "eval_hw": list(depths[0].shape),
            "valid_frac": float(np.mean(np.stack(depths) > 1e-4)), "zdepth_check": checks, "runtime_s": time.time() - t0}
    print(json.dumps(info), flush=True)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="data/eth3d (contains archives/)")
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--workers", type=int, default=7)
    a = ap.parse_args()
    archives, raw = os.path.join(a.root, "archives"), os.path.join(a.root, "raw")
    if not os.path.isdir(os.path.join(raw, "courtyard", "dslr_calibration_jpg")):
        os.makedirs(raw, exist_ok=True)
        subprocess.run(["7z", "x", "-y", f"-o{raw}", os.path.join(archives, "multi_view_training_dslr_jpg.7z")],
                       check=True, stdout=subprocess.DEVNULL)
    scenes = a.scenes.split(",")
    from multiprocessing import Pool
    with Pool(a.workers) as p:
        infos = p.starmap(prep_scene, [(s, raw, a.root, archives) for s in scenes])
    json.dump(infos, open(os.path.join(a.root, "prep_info.json"), "w"), indent=1)
    shutil.rmtree(os.path.join(a.root, "_tmp_depth"), ignore_errors=True)


if __name__ == "__main__":
    main()
