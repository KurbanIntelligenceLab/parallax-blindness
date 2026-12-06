"""P2 second internal readout: VGGT's own tracking head (part of the released VGGT-1B weights; the MapAnything wrapper
loads but never calls it). Same forward as run_models.py; a hook keeps the aggregator's token list, then
model.track_head(tokens, images, patch_start_idx, query_points) runs once, as VGGT.forward does when given query
points (autocast off). Queries: frame-0 VGGT patch centres (the points of the attention readout and p2_raft_ref.py).
Output per sequence: pos [S-1, P, 2] px (frames 1..S-1), vis, conf [S-1, P], t_track (s)."""
import argparse, os, time
import numpy as np
import torch
from run_models import MODEL_CONFIG, load_views
from p2_common import patch_centres


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--iters", type=int, default=None)
    a = ap.parse_args()
    from mapanything.models import init_model_from_config
    device = "cuda"; cfg = MODEL_CONFIG["vggt"]
    model = init_model_from_config("vggt", device=device).eval()
    assert model.model.track_head is not None
    cur = {}
    model.model.aggregator.register_forward_hook(lambda m, i, o: cur.__setitem__("agg", o))
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    os.makedirs(a.out_dir, exist_ok=True)
    qp = torch.from_numpy(patch_centres(cfg["resolution"])).float().to(device)[None]
    print(f"[p2_track] gpu={torch.cuda.get_device_name(0)} n_seq={len(seqs)} queries={qp.shape[1]}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(a.out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
        images = torch.stack([v["img"] for v in views], 1)                    # [1, S, 3, H, W] in [0, 1]
        with torch.no_grad():
            model(views)
            tok, ps = cur["agg"]
            torch.cuda.synchronize(); t0 = time.time()
            with torch.autocast("cuda", enabled=False):
                tr, vis, conf = model.model.track_head(tok, images=images, patch_start_idx=ps, query_points=qp, iters=a.iters)
            torch.cuda.synchronize()
        t = tr[-1][0].float().cpu().numpy()                                    # [S, N, 2]
        np.savez_compressed(of, pos=t[1:].astype(np.float32), pos0=t[0].astype(np.float32),
                            vis=vis[0, 1:].float().cpu().numpy(), conf=conf[0, 1:].float().cpu().numpy(),
                            seq_dir=sd, t_track=time.time() - t0)
        if i % 50 == 0:
            print(f"  {i}/{len(seqs)} track {time.time() - t0:.2f}s frame-0 self-err {np.abs(t[0] - qp[0].cpu().numpy()).max():.2f}px", flush=True)
    print("[p2_track] done", flush=True)


if __name__ == "__main__":
    main()
