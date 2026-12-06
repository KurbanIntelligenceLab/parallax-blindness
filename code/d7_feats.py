"""D7: late-layer VGGT features of arbitrary windows, for the twin-trained linear probe (does the probe transfer to real prints?).

The forward pass and the token summaries are those of probe_layers.py (A7 / E4), imported where possible: the model is MapAnything's
init_model_from_config('vggt') wrapper with the released weights (as A7 / E4; --ckpt loads a state dict as run_models.py does), the
inputs come from run_models.load_views (518 x 518, identity normalisation), forward hooks sit on the aggregator blocks
(probe_layers.get_blocks, execution order) and keep, per hooked block, the four summaries of probe_layers.FEATS: frame-0 patch-token
mean, frame-0 camera token, frame-0 register mean, patch-token mean of frames 1..S-1 (same arithmetic as the probe_layers hook).
Differences to probe_layers.py: no twin meta.json is needed (real windows have none), only the blocks in --blocks are stored
(default global23, the probe's layer), and n_frames is stored (2-view and 3-view windows exist). Frame-0 depth (74 x 74, area
resize) is kept for the check against run_models.py outputs of the same windows.

  python d7_feats.py --seq_list L1 [L2 ...] --out_dir D [--shard k/n] [--blocks global23] [--ckpt PT] [--tag _x]
Output: D/d7feats<tag>_shard<k>of<n>_c<j>.npz, one file per chunk of --chunk windows (a chunk already written is skipped, so a job
that hits its time limit is resumed by resubmitting the same command), with feats [N, B, 4, C] fp16, blocks, feat_names, seq_dir, n_frames, depth0 [N, 74, 74]
fp16, gpu, ckpt.
"""
import argparse, os, time
import numpy as np
import torch
import cv2

from run_models import MODEL_CONFIG, load_views
from probe_layers import FEATS, get_blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True, nargs="+", help="text files, one window directory per line")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th window starting at k")
    ap.add_argument("--blocks", default="global23", help="comma list of aggregator block names to keep")
    ap.add_argument("--ckpt", default=None, help="full VGGT state dict (as run_models.py --ckpt); default: released weights (A7 / E4)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=200, help="windows per output file (resume unit)")
    a = ap.parse_args()

    from mapanything.models import init_model_from_config
    device = "cuda"
    cfg = MODEL_CONFIG["vggt"]
    model = init_model_from_config("vggt", device=device).eval()
    if a.ckpt:
        print(model.model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True), flush=True)
        model = model.to(device).eval()
    blocks_all, ps = get_blocks(model, "vggt")
    names = [b[0] for b in blocks_all]
    keep = a.blocks.split(",")
    bi = [names.index(b) for b in keep]

    k, n = map(int, a.shard.split("/"))
    seqs = [l.strip() for f in a.seq_list for l in open(f) if l.strip()][k::n]
    if a.limit:
        seqs = seqs[:a.limit]
    gpu = torch.cuda.get_device_name(0)
    print(f"[d7_feats] gpu={gpu} blocks={keep} patch_start={ps} n_seq={len(seqs)} ckpt={a.ckpt}", flush=True)

    cur = {}

    def hook(slot):
        def f(mod, inp, out):                                    # identical arithmetic to probe_layers.py
            x = out[0] if isinstance(out, (tuple, list)) else out
            x = x.detach().float().reshape(cur["S"], -1, x.shape[-1])
            cur["buf"][slot] = torch.stack([x[0, ps:].mean(0), x[0, 0], x[0, 1:ps].mean(0), x[1:, ps:].mean((0, 1))]).half().cpu()
        return f

    handles = [blocks_all[b][1].register_forward_hook(hook(j)) for j, b in enumerate(bi)]
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time(); done = 0
    for c0 in range(0, len(seqs), a.chunk):
        of = os.path.join(a.out_dir, f"d7feats{a.tag}_shard{k}of{n}_c{c0 // a.chunk:03d}.npz")
        if os.path.exists(of):
            continue
        part = seqs[c0:c0 + a.chunk]
        feats, depth0, nfr = [], [], []
        for sd in part:
            views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
            cur["S"], cur["buf"] = len(views), [None] * len(bi)
            with torch.no_grad():
                res = model(views)
            assert all(b is not None for b in cur["buf"]), "a hooked block did not run"
            feats.append(torch.stack(cur["buf"]).numpy())
            pc = res[0]["pts3d_cam"][0].float().cpu().numpy()
            pc = pc[0] if pc.ndim == 4 else pc
            depth0.append(cv2.resize(pc[..., 2], (74, 74), interpolation=cv2.INTER_AREA).astype(np.float16))
            nfr.append(len(views))
        np.savez(of + ".tmp.npz", feats=np.stack(feats), blocks=np.array(keep), feat_names=np.array(FEATS), seq_dir=np.array(part),
                 n_frames=np.array(nfr), depth0=np.stack(depth0), gpu=gpu, ckpt=str(a.ckpt), patch_start=ps)
        os.replace(of + ".tmp.npz", of)
        done += len(part)
        print(f"  wrote {of} ({done} new windows, {(time.time() - t0) / done:.2f}s/seq)", flush=True)
    for h in handles:
        h.remove()
    print(f"[d7_feats] shard {k}/{n} complete ({len(seqs)} windows) in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
