"""N1/N2 measured image motion: RAFT-large flow frame 0 -> k (refine_mc.Flow, the flow RBA-select uses; forward-backward
check) on the 518 x 518 twin frames, at refine_ra.textured_sample points of frame 0 (grid step 4, gradient > 4, flow-valid:
the points refine_ba draws its 1,500 correspondences from, here all of them). Model-independent; n1_signals.py compares
these matches with the motion each model's own depth + cameras imply.
Output per sequence <out>/raft/<key>.npz: p0_k [n_k, 2] and p1_k [n_k, 2] (px, 518 grid) for k = 1..S-1, t_flow.
Usage: n1_raft.py --seq_list L --out $S/n1 [--shard k/n] [--skip_existing]"""
import argparse, os, time
import numpy as np
import torch
from refine_mc import Flow, load_frames
from refine_ra import textured_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    od = os.path.join(a.out, "raft"); os.makedirs(od, exist_ok=True)
    flow = Flow("cuda"); gpu = torch.cuda.get_device_name(0)
    print(f"[n1_raft] gpu={gpu} n_seq={len(seqs)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(od, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        ims = load_frames(sd, 518); t0 = time.time(); out = {}
        for k in range(1, len(ims)):
            fl, ok = flow(ims[0], ims[k]); fl, ok = fl.cpu().numpy().astype(np.float64), ok.cpu().numpy()
            p0 = textured_sample(ims[0], ok)
            xi, yi = p0[:, 0].astype(int), p0[:, 1].astype(int)
            out[f"p0_{k}"] = p0.astype(np.float32); out[f"p1_{k}"] = (p0 + fl[yi, xi]).astype(np.float32)
        np.savez_compressed(of, **out, n_frames=len(ims), seq_dir=sd, gpu=gpu, t_flow=time.time() - t0)
        if i % 100 == 0:
            print(f"  {i}/{len(seqs)} {time.time() - t0:.2f}s", flush=True)
    print("[n1_raft] done", flush=True)


if __name__ == "__main__":
    main()
