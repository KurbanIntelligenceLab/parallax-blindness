"""Network-only DUSt3R / MASt3R (follow-up 21 Oct): pairwise pointmaps, no global alignment.

The official pipelines (DUSt3R + PointCloudOptimizer, MASt3R + sparse GA) mix the network's prior with an
optimiser. Here only the network is scored, to separate the two.
Pairs: (frame 0, frame k) for k = 1..V-1, frame 0 always the FIRST view of the pair (not symmetrised). The
network returns view 1's pointmap in view 1's own camera frame (pred1['pts3d']), i.e. frame 0's geometry
in frame-0 coordinates, estimated from that pair.
Scored depth (depth_z[0], what harness_report / analyze_all read): z of pred1['pts3d'] from the pair
(frame 0, frame V-1), the frame at the full baseline s (F1, F3, TUM put frame k at s * k/(V-1)).
Also saved: depth_pairs [V-1, H, W] and conf_pairs (pairs (0,1), (0,2), (0,3)) for other scorings.
conf = pred1['conf'] of the scored pair. Images: 512 x 512, (x - 0.5)/0.5, as in the full pipelines.
Weights: the same checkpoints and loaders as ext_models.py (verified tensor by tensor in T5a).
Output layout as run_models.py (cam_trans / cam_quats are not estimated here and saved as NaN).
"""
import argparse, os, time, warnings
import numpy as np
import torch
from run_models import load_views, focal_from_rays


def load_net(name):
    from ext_models import CKPT
    if name == "dust3r":
        from mapanything.models.external.dust3r import load_model
        return load_model(CKPT["dust3r"], device="cpu")
    if name == "mast3r":
        from mast3r.model import load_model
        return load_model(CKPT["mast3r"], device="cpu")
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["dust3r", "mast3r"])
    ap.add_argument("--seq_list", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    from dust3r.inference import inference
    device = "cuda"
    net = load_net(a.model).to(device).eval()
    gpu = torch.cuda.get_device_name(0)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()]
    out_dir = os.path.join(a.out_root, a.model); os.makedirs(out_dir, exist_ok=True)
    print(f"[netonly] model={a.model} gpu={gpu} n_seq={len(seqs)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        views = load_views(sd, 512, "dust3r", device)
        V = len(views)
        assert V >= 2, f"network-only scoring needs >= 2 frames: {sd}"
        im = [dict(img=v["img"], idx=k, instance=str(k), true_shape=np.int32([[512, 512]])) for k, v in enumerate(views)]
        pairs = [(im[0], im[k]) for k in range(1, V)]
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            out = inference(pairs, net, device, batch_size=len(pairs), verbose=False)
        torch.cuda.synchronize(); dt = time.time() - t0
        p1 = out["pred1"]["pts3d"].float().cpu().numpy()                 # [V-1, H, W, 3], frame-0 camera frame
        c1 = out["pred1"]["conf"].float().cpu().numpy()                  # [V-1, H, W]
        dep = p1[..., 2].astype(np.float32)
        rd = p1[-1] / np.maximum(np.linalg.norm(p1[-1], axis=-1, keepdims=True), 1e-9)
        np.savez_compressed(of, depth_z=dep[-1:], conf=c1[-1:].astype(np.float32), depth_pairs=dep,
                            conf_pairs=c1.astype(np.float32), cam_trans=np.full((1, 3), np.nan, np.float32),
                            cam_quats=np.full((1, 4), np.nan, np.float32), focal_px=np.array([focal_from_rays(rd)]),
                            res=512, runtime_s=dt, seq_dir=sd, gpu=gpu, scored_pair=np.array([0, V - 1]))
        if i % 200 == 0:
            print(f"  {i}/{len(seqs)} {key} {dt:.3f}s", flush=True)
    print("[netonly] done", flush=True)


if __name__ == "__main__":
    main()
