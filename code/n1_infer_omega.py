"""N1/N2 GPU pass for VGGT-Omega (the eighth model): n1_infer.py's base + perturbation outputs, with run_vggt_omega.py's
loader and output conversion (MapAnything's init_model_from_config, which n1_infer.load_model uses, has no VGGT-Omega).

Same items, same definitions, same output files as n1_infer.py (imported unchanged: dispersion, noisy):
  base   : run_vggt_omega.py's forward and conversion, unchanged (512 x 512, identity norm, depth / depth_conf / pose_enc ->
           depth_z, conf, cam_trans (camera centre), cam_quats (cam2world, xyzw), focal_px) -> <out>/base/vggt_omega/<key>.npz
  reorder: VGGT-Omega uses frame 0 as its reference frame (like VGGT), so it gets n1_infer's ReVar3R-style re-ordering:
           frame k = 1..S-1 moved to the front, outputs mapped back to the original order, Sim(3)-aligned to the base run.
  noise  : as VGGT's cross-check: 3 passes, sigma 2/255 on [0, 1] pixels, clamped, quantised to 8 bit, seeds
           crc32(key) * 4 + j, j = 1..3 (n1_infer's seeds).
  Not computed (no counterpart in VGGT-Omega): pmap (no point head: the model returns pose_enc, depth, depth_conf only) and
  attn (n1_infer's readout is VGGT's layer 15 / head 8 on 14 px patches at 518; n1_signals reads it only on 518 grids).
Output: <out>/base/vggt_omega/<key>.npz and <out>/pert/vggt_omega/<key>.npz, the fields n1_signals.py reads.
Usage: n1_infer_omega.py --seq_list L --out $S/n1 --ckpt C [--shard k/n] [--skip_existing] [--check_dir STORED_BASE_DIR]"""
import argparse, os, time, zlib
import numpy as np
import torch
from run_models import MODEL_CONFIG, load_views
from n1_infer import dispersion, noisy
from run_vggt_omega import w2c_to_c2w, mat_to_quat_xyzw

NAME = "vggt_omega"
N_NOISE = 3


def convert(depth, conf, ext, K):
    """run_vggt_omega.py's conversion of one forward (numpy inputs: depth [V,h,w], conf [V,h,w], ext [V,3,4] camera-from-world,
    K [V,3,3]) -> the run_models output fields."""
    E = ext.astype(np.float64)
    Rc, C = w2c_to_c2w(E[:, :3, :3], E[:, :3, 3])
    return {"depth_z": depth.astype(np.float32), "conf": conf.astype(np.float32), "cam_trans": C.astype(np.float32),
            "cam_quats": mat_to_quat_xyzw(Rc), "focal_px": (0.5 * (K[:, 0, 0] + K[:, 1, 1])).astype(np.float32)}


def infer(model, views):
    from vggt_omega.utils.pose_enc import encoding_to_camera
    images = torch.cat([v["img"] for v in views], 0)                             # [V,3,512,512] in [0, 1]
    with torch.inference_mode():
        p = model(images)
        ext, K = encoding_to_camera(p["pose_enc"], p["images"].shape[-2:])
    return convert(p["depth"][0, ..., 0].float().cpu().numpy(), p["depth_conf"][0].float().cpu().numpy(),
                   ext[0].float().cpu().numpy(), K[0].float().cpu().numpy())


def reorder_runs(run, views):
    """n1_infer's re-ordering: frame k to the front (k = 1..S-1), outputs mapped back to the original frame order."""
    S = len(views); out = []
    for k in range(1, S):
        perm = [k] + [j for j in range(S) if j != k]
        o = run([views[j] for j in perm])
        inv = np.argsort(perm)
        out.append({kk: v[inv] for kk, v in o.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--check_dir", default=None, help="stored base outputs (run_vggt_omega layout) to compare the first items with")
    ap.add_argument("--time_limit_s", type=float, default=0)
    a = ap.parse_args()
    from vggt_omega.models import VGGTOmega
    device = "cuda"; t_start = time.time(); res = MODEL_CONFIG[NAME]["resolution"]
    model = VGGTOmega().to(device).eval()
    print(model.load_state_dict(torch.load(a.ckpt, map_location="cpu"), strict=True), flush=True)
    gpu = torch.cuda.get_device_name(0)
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    bdir, pdir = os.path.join(a.out, "base", NAME), os.path.join(a.out, "pert", NAME)
    os.makedirs(bdir, exist_ok=True); os.makedirs(pdir, exist_ok=True)
    print(f"[n1_infer_omega] gpu={gpu} n_seq={len(seqs)} shard={a.shard} res={res}", flush=True)
    n_check = 0
    run = lambda vs: infer(model, vs)
    for i, sd in enumerate(seqs):
        if a.time_limit_s and time.time() - t_start > a.time_limit_s:
            print(f"[n1_infer_omega] time limit reached after {i} items", flush=True); break
        key = sd.rstrip("/").replace("/", "__")[-180:]
        bf, pf = os.path.join(bdir, key + ".npz"), os.path.join(pdir, key + ".npz")
        if a.skip_existing and os.path.exists(bf) and os.path.exists(pf):
            continue
        views = load_views(sd, res, "identity", device)
        torch.cuda.synchronize(); t0 = time.time()
        base = run(views)
        torch.cuda.synchronize(); dt = time.time() - t0
        extra = {}
        runs = reorder_runs(run, views)
        for kk, v in dispersion(base, runs).items():
            extra["reo_" + kk] = v
        extra["reo_runs_cam_trans"] = np.stack([r["cam_trans"] for r in runs]); extra["reo_runs_cam_quats"] = np.stack([r["cam_quats"] for r in runs])
        nruns = [run(noisy(views, "identity", zlib.crc32(key.encode()) * 4 + j)) for j in range(1, N_NOISE + 1)]
        for kk, v in dispersion(base, nruns).items():
            extra["noi_" + kk] = v
        torch.cuda.synchronize(); dt_all = time.time() - t0
        np.savez_compressed(bf, **base, res=res, runtime_s=dt, seq_dir=sd, gpu=gpu)
        np.savez_compressed(pf, **extra, seq_dir=sd, gpu=gpu, runtime_all_s=dt_all)
        if a.check_dir and n_check < 5:
            cf = os.path.join(a.check_dir, key + ".npz")
            if os.path.exists(cf):
                zc = np.load(cf); n_check += 1
                r = np.nanmedian(np.abs(base["depth_z"] / np.nanmedian(base["depth_z"]) - zc["depth_z"] / np.nanmedian(zc["depth_z"])))
                print(f"  check vs stored ({zc['gpu']}): median |rel depth diff| {r:.2e}, focal {base['focal_px'][0]:.1f} vs "
                      f"{float(zc['focal_px'][0]):.1f}, |dt| {np.abs(base['cam_trans'] - zc['cam_trans']).max():.2e}", flush=True)
        if i % 20 == 0:
            print(f"  {i}/{len(seqs)} {key[-50:]} base {dt:.2f}s all {dt_all:.2f}s avg {(time.time() - t_start) / (i + 1):.2f}s/seq "
                  f"mem={torch.cuda.max_memory_allocated() / 2 ** 30:.1f}GB", flush=True)
    print("[n1_infer_omega] done", flush=True)


if __name__ == "__main__":
    main()
