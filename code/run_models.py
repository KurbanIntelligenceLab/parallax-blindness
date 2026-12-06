"""Run one 3D foundation model on a list of stimulus sequences and save its outputs.

Every model is loaded through MapAnything's benchmarking wrappers (init_model_from_config), so all
models receive the same frames with the per-model resolution and normalisation that MapAnything's
own benchmark uses. Stimuli are square; they are resized to the model resolution (area filter).

Output per sequence (npz): depth_z [V,h,w] (camera-frame z), conf [V,h,w], cam_trans [V,3],
cam_quats [V,4] (cam2world), focal_px [V] (estimated from predicted ray directions, in model pixels),
res (model resolution), runtime_s.
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
import cv2

MODEL_CONFIG = {  # copied from map-anything/scripts/profile_memory_runtime.py
    "mapanything": {"resolution": 518, "norm_type": "dinov2"},
    "vggt": {"resolution": 518, "norm_type": "identity"},
    "vggt_omega": {"resolution": 512, "norm_type": "identity"},
    "pi3": {"resolution": 518, "norm_type": "identity"},
    "pi3x": {"resolution": 518, "norm_type": "identity"},
    "dust3r": {"resolution": 512, "norm_type": "dust3r"},
    "mast3r": {"resolution": 512, "norm_type": "dust3r"},
    "must3r": {"resolution": 512, "norm_type": "dust3r"},
    "da3": {"resolution": 504, "norm_type": "dinov2"},
    "da3_nested": {"resolution": 504, "norm_type": "dinov2"},
    "moge_2": {"resolution": 518, "norm_type": "identity"},
    "cut3r": {"resolution": 512, "norm_type": "dust3r"},   # T5a; CUT3R's own ImgNorm is (x - 0.5) / 0.5
}
DINO_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DINO_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_views(seq_dir, res, norm, device):
    files = sorted(glob.glob(os.path.join(seq_dir, "[0-9][0-9].png")))
    views = []
    for f in files:
        im = cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if im.shape[0] != res or im.shape[1] != res:
            im = cv2.resize(im, (res, res), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(im).float().permute(2, 0, 1)[None] / 255.0
        if norm == "dinov2":
            t = (t - DINO_MEAN) / DINO_STD
        elif norm == "dust3r":
            t = (t - 0.5) / 0.5
        views.append({"img": t.to(device), "true_shape": np.array([[res, res]]), "idx": [0],
                      "instance": [os.path.basename(seq_dir)], "data_norm_type": [norm]})
    return views


def focal_from_rays(rd):
    """rd: [h,w,3] unit ray directions in the camera frame -> focal length in pixels (pinhole fit)."""
    ok = np.abs(rd[..., 2]) > 1e-6
    d = np.where(ok[..., None], rd / np.where(ok, rd[..., 2], 1.0)[..., None], np.nan)
    h, w = d.shape[:2]
    u = np.arange(w) + 0.5 - w / 2
    v = np.arange(h) + 0.5 - h / 2
    sel_x = np.abs(u[None, :]) > w / 8; sel_y = np.abs(v[:, None]) > h / 8   # avoid the centre (0/0)
    fx = np.nanmedian(np.where(sel_x, np.abs(u[None, :]) / np.maximum(np.abs(d[..., 0]), 1e-9), np.nan))
    fy = np.nanmedian(np.where(sel_y, np.abs(v[:, None]) / np.maximum(np.abs(d[..., 1]), 1e-9), np.nan))
    return float(0.5 * (fx + fy))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq_list", required=True, help="text file, one sequence directory per line")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--ckpt", default=None, help="full VGGT state dict (torch.save) to load into the wrapper, e.g. a merged LoRA fine-tune")
    a = ap.parse_args()

    from mapanything.models import init_model_from_config
    device = "cuda"
    cfg = MODEL_CONFIG[a.model]
    if a.model == "mapanything":
        # the benchmark Hydra config does not load trained weights (pretrained_checkpoint_path=None);
        # use the released research checkpoint, as the README recommends for academic use
        from mapanything.models import MapAnything
        model = MapAnything.from_pretrained("facebook/map-anything").to(device).eval()
    elif a.model in ("dust3r", "mast3r", "cut3r"):
        # T5a: DUSt3R / MASt3R with confidence output and a per-call MASt3R cache, CUT3R from its official
        # repo (ext_models.py); Pi3X goes through init_model_from_config below like the pilot models
        from ext_models import load_ext_model
        model = load_ext_model(a.model, device)
    else:
        model = init_model_from_config(a.model, device=device).eval()
    if a.ckpt:
        assert a.model == "vggt", "--ckpt is implemented for the VGGT wrapper only"
        print(model.model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True), flush=True)
        model = model.to(device).eval()
    gpu = torch.cuda.get_device_name(0)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()]
    out_dir = os.path.join(a.out_root, a.model)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[run_models] model={a.model} gpu={gpu} n_seq={len(seqs)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            if a.model == "mapanything":
                res = model.infer(views, memory_efficient_inference=False, use_amp=True, amp_dtype="bf16",
                                  apply_mask=False, mask_edges=False, apply_confidence_mask=False)
            else:
                res = model(views)
        torch.cuda.synchronize(); dt = time.time() - t0
        depth, conf, ct, cq, foc = [], [], [], [], []
        for r in res:
            pc = r["pts3d_cam"][0].float().cpu().numpy()
            if pc.ndim == 4:
                pc = pc[0]
            depth.append(pc[..., 2].astype(np.float32))
            c = r.get("conf")
            cc = c[0].float().cpu().numpy().astype(np.float32) if c is not None else np.ones_like(pc[..., 2])
            conf.append(cc.reshape(pc.shape[:2]))
            ct.append(r["cam_trans"][0].float().cpu().numpy())
            cq.append(r["cam_quats"][0].float().cpu().numpy())
            foc.append(focal_from_rays(r["ray_directions"][0].float().cpu().numpy()))
        np.savez_compressed(of, depth_z=np.stack(depth), conf=np.stack(conf), cam_trans=np.stack(ct),
                            cam_quats=np.stack(cq), focal_px=np.array(foc), res=cfg["resolution"],
                            runtime_s=dt, seq_dir=sd, gpu=gpu)
        if i % 25 == 0:
            print(f"  {i}/{len(seqs)} {key} {dt:.2f}s mem={torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
    print("[run_models] done", flush=True)


if __name__ == "__main__":
    main()
