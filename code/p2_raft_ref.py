"""P2 reference: RAFT-large correspondences (the flow refine_ba.py uses) sampled at VGGT's patch centres, so attention
readouts and external flow are compared on the same points. Output per sequence: pos [S-1, P, 2] px, ok [S-1, P]
(forward-backward consistent), t_flow (s)."""
import argparse, os, time
import numpy as np
import torch
from refine_mc import Flow, load_frames
from p2_common import patch_centres, bilinear


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    os.makedirs(a.out_dir, exist_ok=True)
    flow = Flow("cuda"); xy0 = patch_centres(518)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(a.out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        ims = load_frames(sd, 518)
        torch.cuda.synchronize(); t0 = time.time()
        pos, oks = [], []
        for k in range(1, len(ims)):
            fl, ok = flow(ims[0], ims[k])
            fl, ok = fl.cpu().numpy().astype(np.float64), ok.cpu().numpy()
            d = np.stack([bilinear(fl[..., 0] + 1e3, xy0) - 1e3, bilinear(fl[..., 1] + 1e3, xy0) - 1e3], 1)
            pos.append(xy0 + d); oks.append(ok[np.round(xy0[:, 1]).astype(int), np.round(xy0[:, 0]).astype(int)])
        torch.cuda.synchronize()
        np.savez_compressed(of, pos=np.stack(pos).astype(np.float32), ok=np.stack(oks), seq_dir=sd, t_flow=time.time() - t0)
        if i % 100 == 0:
            print(f"  {i}/{len(seqs)} {time.time() - t0:.2f}s", flush=True)
    print("[p2_raft_ref] done", flush=True)


if __name__ == "__main__":
    main()
