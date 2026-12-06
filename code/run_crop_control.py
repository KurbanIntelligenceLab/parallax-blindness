"""Follow-up 21 Oct (optional control): does the square 512 x 512 input matter for DUSt3R / MASt3R / CUT3R?

These models were trained on non-square 512 crops; the main runs feed 512 x 512. Here every frame is resized
to 512 x 512 exactly as in run_models.load_views and then centre-cropped to 512 wide x 384 high (rows 64..447),
which is what the official DUSt3R / CUT3R loaders do with a square image (4:3 crop). The prediction (384 x 512)
is written back into a 512 x 512 canvas at rows 64..447; the rest is 0 (depth 0 = excluded by the analysis
masks, which require pred > 0), so harness_report / t5a_paired read it unchanged and the GT stays aligned.
Compare with the square run restricted to the same rows (t5a_mask_rows.py) to isolate the input shape.
"""
import argparse, os, time
import numpy as np
import torch
from run_models import MODEL_CONFIG, load_views, focal_from_rays

Y0, Y1 = 64, 448


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["dust3r", "mast3r", "cut3r"])
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    from ext_models import load_ext_model
    device = "cuda"
    model = load_ext_model(a.model, device)
    cfg = MODEL_CONFIG[a.model] if a.model in MODEL_CONFIG else {"resolution": 512, "norm_type": "dust3r"}
    assert cfg["resolution"] == 512 and cfg["norm_type"] == "dust3r"
    gpu = torch.cuda.get_device_name(0)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()]
    out_dir = os.path.join(a.out_root, a.model); os.makedirs(out_dir, exist_ok=True)
    print(f"[crop] model={a.model} gpu={gpu} n_seq={len(seqs)} rows {Y0}..{Y1 - 1}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        views = load_views(sd, 512, "dust3r", device)
        for v in views:
            v["img"] = v["img"][:, :, Y0:Y1, :].contiguous(); v["true_shape"] = np.array([[Y1 - Y0, 512]])
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            res = model(views)
        torch.cuda.synchronize(); dt = time.time() - t0
        depth, conf, ct, cq, foc = [], [], [], [], []
        for r in res:
            pc = r["pts3d_cam"][0].float().cpu().numpy()
            pc = pc[0] if pc.ndim == 4 else pc
            d = np.zeros((512, 512), np.float32); d[Y0:Y1] = pc[..., 2]
            c = np.zeros((512, 512), np.float32); c[Y0:Y1] = r["conf"][0].float().cpu().numpy().reshape(pc.shape[:2])
            depth.append(d); conf.append(c)
            ct.append(r["cam_trans"][0].float().cpu().numpy()); cq.append(r["cam_quats"][0].float().cpu().numpy())
            foc.append(focal_from_rays(r["ray_directions"][0].float().cpu().numpy()))
        np.savez_compressed(of, depth_z=np.stack(depth), conf=np.stack(conf), cam_trans=np.stack(ct), cam_quats=np.stack(cq),
                            focal_px=np.array(foc), res=512, runtime_s=dt, seq_dir=sd, gpu=gpu, crop_rows=np.array([Y0, Y1]))
        if i % 100 == 0:
            print(f"  {i}/{len(seqs)} {key} {dt:.2f}s", flush=True)
    print("[crop] done", flush=True)


if __name__ == "__main__":
    main()
