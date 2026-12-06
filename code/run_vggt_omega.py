"""Run VGGT-Omega on stimulus sequences and save the outputs in run_models.py's npz format (YAPILACAKLAR 1.4 / AI report C6).

Model: VGGT-Omega (Wang et al., CVPR 2026), code facebookresearch/vggt-omega @ 48b23c8 (`$R/code/third_party/vggt-omega`,
FAIR Noncommercial Research License), checkpoint vggt_omega_1b_512.pt (md5 bc5302eada6222303c5e5f8d7dbce709), the authors'
recommended checkpoint for in-the-wild use. run_models.py (frozen) loads every other model through MapAnything; it has a
`vggt_omega` resolution entry (512) but no loader, so this file adds one with the same frames and the same output fields, and
refine_ba.py / harness_report.py / the glue read the result unchanged.

Frames: run_models.load_views (square stimulus, cv2 INTER_AREA to 512, RGB in [0, 1], no normalisation = norm "identity"); for
square frames VGGT-Omega's own loader gives 512 x 512 too (balanced mode, 32 x 32 patches of 16 px).
Outputs: `depth` (camera-frame z) and `depth_conf`; `pose_enc` -> camera-from-world extrinsics [R | T] (OpenCV) and pinhole
intrinsics (vggt_omega.utils.pose_enc.encoding_to_camera). Saved as run_models does: depth_z [V,h,w], conf [V,h,w],
cam_trans [V,3] = camera centre -R^T T (camera-to-world translation), cam_quats [V,4] = camera-to-world rotation R^T as a
scalar-last quaternion (x, y, z, w; refine_mc.quat_to_R / VGGT mat_to_quat convention), focal_px [V] = (fx + fy) / 2 in model
pixels, res, runtime_s, seq_dir, gpu.
Usage: run_vggt_omega.py --seq_list L --out_root O --ckpt C [--skip_existing]      (writes O/vggt_omega/<key>.npz)"""
import argparse, os, time
import numpy as np
import torch

from run_models import load_views, MODEL_CONFIG

NAME = "vggt_omega"


def w2c_to_c2w(R, T):
    """Camera-from-world [R | T] (OpenCV) -> camera-to-world rotation R^T and camera centre -R^T T."""
    Rc = np.transpose(R, (0, 2, 1))
    return Rc, -np.einsum("vij,vj->vi", Rc, T)


def mat_to_quat_xyzw(Rm):
    """Rotation matrices [V,3,3] -> unit quaternions [V,4], scalar last (scipy's convention, = VGGT mat_to_quat)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(Rm).as_quat().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out_root", required=True)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera
    device = "cuda"; res = MODEL_CONFIG[NAME]["resolution"]
    model = VGGTOmega().to(device).eval()
    print(model.load_state_dict(torch.load(a.ckpt, map_location="cpu"), strict=True), flush=True)
    gpu = torch.cuda.get_device_name(0)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()]
    out_dir = os.path.join(a.out_root, NAME); os.makedirs(out_dir, exist_ok=True)
    print(f"[run_vggt_omega] gpu={gpu} n_seq={len(seqs)} res={res}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        views = load_views(sd, res, "identity", device)
        images = torch.cat([v["img"] for v in views], 0)                       # [V,3,512,512] in [0, 1]
        torch.cuda.synchronize(); t0 = time.time()
        with torch.inference_mode():
            p = model(images)
            ext, K = encoding_to_camera(p["pose_enc"], p["images"].shape[-2:])
        torch.cuda.synchronize(); dt = time.time() - t0
        depth = p["depth"][0, ..., 0].float().cpu().numpy().astype(np.float32)   # [V,h,w], camera z
        conf = p["depth_conf"][0].float().cpu().numpy().astype(np.float32)
        E = ext[0].float().cpu().numpy().astype(np.float64); Km = K[0].float().cpu().numpy()
        Rc, C = w2c_to_c2w(E[:, :3, :3], E[:, :3, 3])
        np.savez_compressed(of, depth_z=depth, conf=conf, cam_trans=C.astype(np.float32), cam_quats=mat_to_quat_xyzw(Rc),
                            focal_px=(0.5 * (Km[:, 0, 0] + Km[:, 1, 1])).astype(np.float32), res=res, runtime_s=dt, seq_dir=sd, gpu=gpu)
        if i % 25 == 0:
            print(f"  {i}/{len(seqs)} {key} {dt:.2f}s mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    print("[run_vggt_omega] done", flush=True)


if __name__ == "__main__":
    main()
