"""P2 (Idea 3): parallax-aware decoding (PAD), training-free. Contrast the multi-view pass with the single-view pass of
the same frames and extrapolate the tokens the frozen heads read:
    h = h_multi + w * (h_multi - h_mono)
  VGGT: aggregator outputs at the layers the heads read that are >= 11 (depth head 11, 17, 23; the camera head reads
        layer 23's camera token). --tokens patch: patch tokens only (cameras unchanged); --tokens all: special tokens
        too (the camera token moves, so the cameras can change).
  pi3 : the decoder output the heads read (concatenation of the last two decoder blocks); point, confidence and
        camera decoders all read it, so --tokens patch already changes the cameras.
  h_mono = each frame run alone (S = 1; it becomes its own reference frame). w = 0 reproduces the model.
Block-level variant (--block_beta): no mono pass; the residual of every global block >= 11 (VGGT global_blocks[11:],
pi3 decoder blocks 23, 25, ..., 35) is scaled by (1 + beta): x_out = x_in + (1 + beta) (block(x_in) - x_in).
One forward per (sequence, setting) through the unchanged MapAnything wrapper, so outputs are in run_models.py form.
Output per sequence: for each setting, frame-0 depth and conf, and all cameras / focal (depth0, conf0, cam_trans,
cam_quats, focal_px stacked over settings), settings, seq_dir."""
import argparse, os, time
import numpy as np
import torch
from run_models import MODEL_CONFIG, load_views
from p2_cf import outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3"])
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--w", default="0,0.25,0.5,1,2", help="comma or colon list (colons survive sbatch --export)"); ap.add_argument("--tokens", default="patch", choices=["patch", "all"])
    ap.add_argument("--block_beta", default="", help="comma list of beta for the block-level variant (instead of PAD)")
    ap.add_argument("--min_layer", type=int, default=11)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    from mapanything.models import init_model_from_config
    device = "cuda"; cfg = MODEL_CONFIG[a.model]
    model = init_model_from_config(a.model, device=device).eval()
    st = {"cache": None, "w": 0.0, "beta": 0.0}
    if a.block_beta:
        settings = [("beta", float(b)) for b in a.block_beta.replace(":", ",").split(",")]
        if a.model == "vggt":
            blocks = list(model.model.aggregator.global_blocks)[a.min_layer:]
        else:
            blocks = [model.model.decoder[2 * l + 1] for l in range(a.min_layer, len(model.model.decoder) // 2)]
        for b in blocks:
            def hook(m, inp, out):
                return inp[0] + (1 + st["beta"]) * (out - inp[0]) if st["beta"] != 0 else out
            b.register_forward_hook(hook)
    else:
        settings = [("w", float(w)) for w in a.w.replace(":", ",").split(",")]
        if a.model == "vggt":
            agg = model.model.aggregator; orig = agg.forward
            layers = [l for l in model.model.depth_head.intermediate_layer_idx if l >= a.min_layer] \
                if hasattr(model.model.depth_head, "intermediate_layer_idx") else [11, 17, 23]
            layers = sorted(set(layers) | {len(agg.global_blocks) - 1})

            def fwd(images, *ar, **kw):
                if st["cache"] is None:
                    multi, ps = orig(images, *ar, **kw)
                    monos = [orig(images[:, s:s + 1], *ar, **kw)[0] for s in range(images.shape[1])]
                    mono = {i: torch.cat([m[i] for m in monos], 1) for i in layers}
                    st["cache"] = (multi, mono, ps)
                multi, mono, ps = st["cache"]
                out = list(multi)
                for i in layers:
                    d = multi[i] - mono[i]
                    if a.tokens == "patch":
                        d = d.clone(); d[:, :, :ps] = 0
                    out[i] = multi[i] + st["w"] * d
                return out, ps
            agg.forward = fwd
        else:
            net = model.model; orig = net.decode; ps = net.patch_start_idx

            def dec(hidden, N, H, W):
                if st["cache"] is None:
                    multi, pos = orig(hidden, N, H, W)
                    mono = torch.cat([orig(hidden[s:s + 1], 1, H, W)[0] for s in range(N)], 0)
                    st["cache"] = (multi, mono, pos)
                multi, mono, pos = st["cache"]
                d = multi - mono
                if a.tokens == "patch":
                    d = d.clone(); d[:, :ps] = 0
                return multi + st["w"] * d, pos
            net.decode = dec
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"[p2_pad] model={a.model} settings={settings} tokens={a.tokens} n_seq={len(seqs)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(a.out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        t0 = time.time(); views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
        st["cache"] = None; R = []
        for name, v in settings:
            st["w" if name == "w" else "beta"] = v
            with torch.no_grad():
                R.append(outputs(model(views)))
        st["cache"] = None
        np.savez_compressed(of, depth0=np.stack([r[0][0] for r in R]), conf0=np.stack([r[1][0] for r in R]),
                            depth_z1=np.stack([r[0][1] for r in R]),
                            cam_trans=np.stack([r[2] for r in R]), cam_quats=np.stack([r[3] for r in R]),
                            focal_px=np.stack([r[4] for r in R]), settings=np.array([f"{n}={v}" for n, v in settings]),
                            tokens=a.tokens, model=a.model, res=cfg["resolution"], seq_dir=sd, t=time.time() - t0)
        if i % 50 == 0:
            print(f"  {i}/{len(seqs)} {time.time() - t0:.2f}s", flush=True)
    print("[p2_pad] done", flush=True)


if __name__ == "__main__":
    main()
