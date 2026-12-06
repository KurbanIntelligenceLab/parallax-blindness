"""run_models.py for frames that are not square (A6 phone captures): VGGT through MapAnything's wrapper, as run_models.py, but
every frame is fed at its own size (height and width multiples of 14, e.g. 294 x 518) instead of being squashed to res x res.

Same call and outputs as run_models.py (depth_z [V,h,w], conf, cam_trans, cam_quats, focal_px in output-grid pixels, res), plus
res_hw = [h, w], which refine_ba.frame0_grid reads (the RBA then works on the depth grid, square or not).
Usage: run_models_ns.py --seq_list L --out_root O [--ckpt vggt_base_full.pt] [--skip_existing]   (writes O/vggt/<key>.npz)
"""
import argparse, glob, os, time
import numpy as np
import torch
import cv2
from run_models import focal_from_rays


def load_views_hw(seq_dir, device):
    views, hw = [], None
    for f in sorted(glob.glob(os.path.join(seq_dir, "[0-9][0-9].png"))):
        im = cv2.cvtColor(cv2.imread(f, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        assert h % 14 == 0 and w % 14 == 0, f"{f}: {h}x{w} is not a multiple of the patch size 14"
        assert hw in (None, (h, w)), f"{seq_dir}: frames differ in size"
        hw = (h, w)
        t = torch.from_numpy(im).float().permute(2, 0, 1)[None] / 255.0
        views.append({"img": t.to(device), "true_shape": np.array([[h, w]]), "idx": [0], "instance": [os.path.basename(seq_dir)],
                      "data_norm_type": ["identity"]})
    return views, hw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out_root", required=True)
    ap.add_argument("--ckpt", default=None, help="full VGGT state dict (torch.save), as run_models.py --ckpt")
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    from mapanything.models import init_model_from_config
    device = "cuda"
    model = init_model_from_config("vggt", device=device).eval()
    if a.ckpt:
        print(model.model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True), flush=True)
        model = model.to(device).eval()
    gpu = torch.cuda.get_device_name(0)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()]
    out_dir = os.path.join(a.out_root, "vggt"); os.makedirs(out_dir, exist_ok=True)
    print(f"[run_models_ns] gpu={gpu} n_seq={len(seqs)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        views, (h, w) = load_views_hw(sd, device)
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            res = model(views)
        torch.cuda.synchronize(); dt = time.time() - t0
        depth, conf, ct, cq, foc = [], [], [], [], []
        for r in res:
            pc = r["pts3d_cam"][0].float().cpu().numpy()
            if pc.ndim == 4:
                pc = pc[0]
            depth.append(pc[..., 2].astype(np.float32))
            c = r.get("conf")
            conf.append((c[0].float().cpu().numpy().astype(np.float32) if c is not None else np.ones_like(pc[..., 2])).reshape(pc.shape[:2]))
            ct.append(r["cam_trans"][0].float().cpu().numpy()); cq.append(r["cam_quats"][0].float().cpu().numpy())
            foc.append(focal_from_rays(r["ray_directions"][0].float().cpu().numpy()))
        np.savez_compressed(of, depth_z=np.stack(depth), conf=np.stack(conf), cam_trans=np.stack(ct), cam_quats=np.stack(cq),
                            focal_px=np.array(foc), res=max(h, w), res_hw=np.array([h, w]), runtime_s=dt, seq_dir=sd, gpu=gpu)
        print(f"  {i}/{len(seqs)} {key[-70:]} {h}x{w} {dt:.2f}s", flush=True)
    print("[run_models_ns] done", flush=True)


if __name__ == "__main__":
    main()
