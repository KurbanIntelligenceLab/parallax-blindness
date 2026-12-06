"""P2b (GPU): RobustVGGT-style view rejection (Han et al., CVPR 2026, arXiv 2512.04012) as a baseline, VGGT only.

Re-implementation of github.com/cvlab-kaist/RobustVGGT robust_vggt.py (read 27 Oct 2026), same preprocessing as
p2b_infer.py (square padding, 518):
  attention  global block 23: q of the first view's patch tokens against k of all tokens, softmax, mean over heads and
             query patches -> one value per key token; per view, the patch-token values are min-max normalised with
             the global min / max over all views and averaged (the repo upsamples each view's patch map bilinearly to
             H x W before averaging; we average on the patch grid, which differs only by the interpolation weights)
  feature    aggregated tokens of layer 23, global half (channels 1024:), patch tokens, L2-normalised; mean over all
             token pairs of the cosine with the first view
  score      0.5 * minmax(attention) + 0.5 * minmax(feature) across the views (eps 1e-6); views with score < 0.4
             (repo default --rej-thresh) are rejected, view 0 never; VGGT is rerun on the kept views.
Output npz per item: rv_score [S], rv_keep [S] bool, E_base [S,3,4] (first pass), E_kept [n_keep,3,4] (rerun; = the first
pass when nothing is rejected).
Usage: p2b_robust.py --items F.json ... --out DIR [--shard k/n] [--thresh 0.4]
"""
import argparse, json, os, sys, time, traceback
import numpy as np
import torch
from p2b_infer import load_inputs, VGGTModel


def scores(model, x):
    m = model.model
    store = {}
    attn = m.aggregator.global_blocks[23].attn
    hq = attn.q_norm.register_forward_hook(lambda mod, i, o: store.__setitem__("q", o))
    hk = attn.k_norm.register_forward_hook(lambda mod, i, o: store.__setitem__("k", o))
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
        tokens, ps = m.aggregator(x[None])
    hq.remove(); hk.remove()
    S = x.shape[0]
    q, k = store["q"].float(), store["k"].float()     # [1, H, N, d]: q_norm / k_norm outputs, before RoPE (repo hooks)
    N = q.shape[2]; T = N // S; P = T - ps
    qf = q[:, :, ps:T]                                                  # first view's patch tokens
    probs = torch.softmax(qf @ k.transpose(-1, -2) * q.shape[-1] ** -0.5, -1)   # [1, H, P, N]
    a = probs.mean(1).mean(1)[0]                                        # [N]
    pa = torch.stack([a[s * T + ps:(s + 1) * T] for s in range(S)])     # [S, P]
    pa = (pa - pa.min()) / (pa.max() - pa.min() + 1e-6)
    att = pa.mean(1)
    f = tokens[23][0, :, ps:, 1024:].float()                            # [S, P, 1024]
    f = f / f.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos = torch.einsum("sic,jc->sij", f, f[0]).mean(-1).mean(-1)        # [S]
    mm = lambda v: (v - v.min()) / (v.max() - v.min() + 1e-6)
    return (0.5 * mm(att) + 0.5 * mm(cos)).cpu().numpy(), att.cpu().numpy(), cos.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--thresh", type=float, default=0.4)
    a = ap.parse_args()
    items = [it for f in a.items for it in json.load(open(f))]
    k_, n_ = map(int, a.shard.split("/"))
    items = items[k_::n_]
    model = VGGTModel("cuda", att_heads="")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); nrej = 0
    for n, it in enumerate(items):
        of = os.path.join(a.out, it["id"] + ".npz")
        if os.path.exists(of):
            continue
        try:
            _, x, _, _ = load_inputs(it["paths"], "cuda")
            sc, att, cos = scores(model, x)
            keep = sc >= a.thresh; keep[0] = True
            base = model(x)
            Ek = model(x[np.nonzero(keep)[0].tolist()])["E"] if not keep.all() else base["E"]
            nrej += int((~keep).sum())
            np.savez_compressed(of, rv_score=sc, rv_att=att, rv_cos=cos, rv_keep=keep, E_base=base["E"], E_kept=Ek,
                                thresh=a.thresh)
        except Exception:
            print("FAIL", it["id"], traceback.format_exc()[-800:], flush=True)
        if n % 25 == 0:
            print(f"  {n}/{len(items)} rejected so far {nrej} views {time.time() - t0:.0f}s", flush=True)
    print(f"[p2b_robust] done, rejected {nrej} views", flush=True)


if __name__ == "__main__":
    main()
