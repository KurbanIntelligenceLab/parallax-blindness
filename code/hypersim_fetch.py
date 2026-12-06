"""Fetch a few frames (tonemapped colour + depth) per Hypersim scene with HTTP range requests,
without downloading the multi-GB scene zips. Converts Euclidean distance to planar z.

Hypersim (Roberts et al., ICCV 2021), CC BY-SA 3.0. Standard scenes only: 1024x768, 60 deg
horizontal FoV, no lens shift (selected from metadata_camera_parameters.csv).
"""
import argparse, io, os, re
import numpy as np

URL = "https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/{}.zip"


def fetch_scene(scene, out, n_frames=2):
    from remotezip import RemoteZip
    import h5py, cv2
    with RemoteZip(URL.format(scene)) as z:
        names = z.namelist()
        cols = sorted(n for n in names if re.search(r"scene_cam_00_final_preview/frame\.\d+\.tonemap\.jpg$", n))
        if not cols:
            return 0
        picks = [cols[0], cols[len(cols) // 2]][:n_frames]
        made = 0
        for c in picks:
            fid = re.search(r"frame\.(\d+)\.", c).group(1)
            dname = c.replace("final_preview", "geometry_hdf5").replace(f"frame.{fid}.tonemap.jpg", f"frame.{fid}.depth_meters.hdf5")
            if dname not in names:
                continue
            rgb = cv2.imdecode(np.frombuffer(z.read(c), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
            with h5py.File(io.BytesIO(z.read(dname)), "r") as h:
                dist = np.asarray(h["dataset"], np.float32)
            H, W = dist.shape
            f = (W / 2) / np.tan(np.radians(60) / 2)
            u = np.arange(W) + 0.5 - W / 2; v = np.arange(H) + 0.5 - H / 2
            norm = np.sqrt((u[None, :] / f) ** 2 + (v[:, None] / f) ** 2 + 1)
            zplanar = dist / norm
            valid = np.isfinite(zplanar)
            if valid.mean() < 0.98:                      # skip frames with sky / missing depth
                continue
            K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
            np.savez_compressed(os.path.join(out, f"{scene}_{fid}.npz"), rgb=rgb, z=zplanar, K=K)
            made += 1
        return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    total = 0
    for s in [l.strip() for l in open(a.scenes) if l.strip()]:
        try:
            n = fetch_scene(s, a.out)
        except Exception as e:
            print(s, "ERR", e, flush=True); continue
        total += n
        print(s, n, flush=True)
    print("frames:", total)
