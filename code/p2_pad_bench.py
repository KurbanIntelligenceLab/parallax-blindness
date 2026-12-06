"""P2 (Idea 3), standard benchmarks: the block-level PAD variant (residual of every global block >= 11 scaled by
1 + beta: VGGT aggregator.global_blocks[11:], pi3 decoder blocks 23, 25, ..., 35) on Pilot 2b's items, through
Pilot 2b's own model runners and inputs (p2b_infer.VGGTModel / Pi3Model, load_inputs; imported unchanged) and its GT
sampling (p2b_eval.load_gt, grid_map, samp_bil, absrel_frame). beta = 0 is the model. Per item and beta: per-frame
AbsRel and delta < 1.25 (one median scale per frame, GT grid) and the relative-pose errors of all pairs
(p2b_geom.rel_pose_errors_np) -> AUC@5 / @15 / @30. Writes one JSON line per (item, beta)."""
import argparse, json, os, sys, time
import numpy as np
import torch
import p2b_infer as PI
import p2b_eval as PE
import p2b_geom as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--model", default="vggt", choices=["vggt", "pi3"])
    ap.add_argument("--beta", default="0:0.1:0.25:0.5"); ap.add_argument("--min_layer", type=int, default=11)
    ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    device = "cuda"
    M = PI.VGGTModel(device) if a.model == "vggt" else PI.Pi3Model(device)
    net = M.model
    blocks = list(net.aggregator.global_blocks)[a.min_layer:] if a.model == "vggt" else \
        [net.decoder[2 * l + 1] for l in range(a.min_layer, len(net.decoder) // 2)]
    st = {"beta": 0.0}
    for b in blocks:
        b.register_forward_hook(lambda m, inp, out: inp[0] + (1 + st["beta"]) * (out - inp[0]) if st["beta"] != 0 else out)
    betas = [float(x) for x in a.beta.replace(",", ":").split(":")]
    items = [it for f in a.items for it in json.load(open(f))]
    k_, n_ = map(int, a.shard.split("/")); items = items[k_::n_]
    fo = open(a.out, "a")
    for it in items:
        t0 = time.time()
        im1024, x, coords, box = PI.load_inputs(it["paths"], device)
        S = x.shape[0]
        cm = PI.content_mask(box)
        gt_w2c = np.array(it["gt_w2c"], np.float64)
        dense = it.get("depth") is not None
        if dense:
            Dg, Kg, Eg = PE.load_gt(it); Hg, Wg = Dg.shape[1:]
        for beta in betas:
            st["beta"] = beta
            o = M(x) if a.model == "vggt" else M(x, valid=cm)
            re, te = G.rel_pose_errors_np(o["E"], gt_w2c)
            rec = {"id": it["id"], "bench": it["bench"], "setting": it["setting"], "group": it["group"], "model": a.model,
                   "beta": beta, "auc5": G.auc(re, te, 5), "auc15": G.auc(re, te, 15), "auc30": G.auc(re, te, 30),
                   "rot_med": float(np.median(re)), "tdir_med": float(np.median(te))}
            if dense:
                ab, d1 = [], []
                for s in range(S):
                    xx, yy = PE.grid_map(box[s], Hg, Wg)
                    pd_ = PE.samp_bil(o["depth"][s].astype(np.float64), xx, yy)
                    m = (Dg[s] > 0) & (pd_ > 0)
                    if m.sum() < 100:
                        continue
                    err, sc = PE.absrel_frame(pd_, Dg[s], m)
                    r = np.maximum(sc * pd_[m] / Dg[s][m], Dg[s][m] / (sc * pd_[m]))
                    ab.append(float(err[m].mean())); d1.append(float((r < 1.25).mean()))
                rec.update(absrel=float(np.mean(ab)), d125=float(np.mean(d1)), n_frames=len(ab))
            fo.write(json.dumps(rec) + "\n"); fo.flush()
        print(f"  {it['id']} {time.time() - t0:.1f}s", flush=True)
    print("[p2_pad_bench] done", flush=True)


if __name__ == "__main__":
    main()
