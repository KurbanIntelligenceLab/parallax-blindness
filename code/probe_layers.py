"""Layer-wise features of VGGT / pi3 on the scene-vs-print twins, for linear probes ("why" analysis).

Question: does the network represent that a print is flat (parallax evidence) somewhere inside, even though its
geometry output reads the print as 3D? We record, for every transformer block, compact summaries of the tokens of
FRAME 0, which is the same image in the two twins (pixel-identical in the raw set; in the processed h2s2 set the
two copies differ only by independent fresh noise): any systematic scene/print difference in frame-0 tokens can only
come from the other frames through global attention (frame-attention blocks before the first global block, and all
blocks at s = 0, are built-in nulls). Per block we keep (fp16):
  f0_patch  mean of frame-0 patch tokens
  f0_tok0   first special token of frame 0 (VGGT: camera token; pi3: register 0)
  f0_reg    mean of the other special tokens of frame 0 (VGGT: 4 registers; pi3: registers 1-4)
  oth_patch mean of the patch tokens of frames 1..S-1
Blocks are hooked in execution order: VGGT aggregator frame_0, global_0, frame_1, ... (48); pi3 decoder 0..35
(even = frame attention, odd = global attention). The model is loaded and fed exactly as in run_models.py
(MapAnything wrappers), and frame-0 depth and confidence are stored (area-resized to 74x74) so output-level
references (confidence / geometry AUROC) are computed on the same sequences.

E4 control (option --random_init SEED, off by default; VGGT and pi3): same architecture, forward code and inputs,
weights random under a fixed seed (all random incl. the DINOv2 encoder; VGGT only: --random_keep_dino keeps
MapAnything's pretrained DINOv2 encoder); the npz field ckpt then reads 'random_init[_dinov2]_seed<SEED>'.

Output: <out_dir>/<model>_shard<k>of<n>.npz with feats [N, B, 4, C] fp16, block names, depth0/conf0 [N,74,74],
seq_dir, cls, s, s_achieved, src_scene.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import cv2

from run_models import MODEL_CONFIG, load_views

FEATS = ["f0_patch", "f0_tok0", "f0_reg", "oth_patch"]


def get_blocks(model, name):
    """[(block name, module, patch_start_idx)] in execution order."""
    if name == "vggt":
        agg = model.model.aggregator
        assert list(agg.aa_order) == ["frame", "global"] and agg.aa_block_size == 1
        out = []
        for i in range(len(agg.frame_blocks)):
            out += [(f"frame{i:02d}", agg.frame_blocks[i]), (f"global{i:02d}", agg.global_blocks[i])]
        return out, agg.patch_start_idx
    if name == "pi3":
        dec = model.model.decoder
        return [(f"{'frame' if i % 2 == 0 else 'global'}{i // 2:02d}", dec[i]) for i in range(len(dec))], model.model.patch_start_idx
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["vggt", "pi3"])
    ap.add_argument("--seq_list", required=True, nargs="+", help="text files, one sequence directory per line")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--shard", default="0/1", help="k/n: this job takes every n-th sequence starting at k")
    ap.add_argument("--limit", type=int, default=0, help="unit test: first N sequences of the shard")
    ap.add_argument("--ckpt", default=None, help="full VGGT state dict (merged fine-tune), as run_models.py --ckpt")
    ap.add_argument("--tag", default="", help="suffix of the output name, e.g. the checkpoint tag")
    ap.add_argument("--random_init", type=int, default=None,
                    help="E4 control: VGGT / pi3 with random weights built under this torch seed (default None = trained "
                         "weights). Everything random, the DINOv2 patch encoder too (its pretrained=False init, as the "
                         "original VGGT codebase builds it), unless --random_keep_dino")
    ap.add_argument("--random_keep_dino", action="store_true",
                    help="with --random_init: MapAnything's own VGGT(...) init, i.e. pretrained DINOv2 encoder via "
                         "torch.hub (cached), aggregator blocks and heads random")
    a = ap.parse_args()

    from mapanything.models import init_model_from_config
    device = "cuda"
    cfg = MODEL_CONFIG[a.model]
    model = init_model_from_config(a.model, device=device).eval()
    if a.ckpt:
        assert a.model == "vggt", "--ckpt is implemented for the VGGT wrapper only"
        print(model.model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True), flush=True)
        model = model.to(device).eval()
    if a.random_init is not None:
        # E4: same architecture and forward code (MapAnything's model classes), random weights under a fixed seed.
        # VGGT: its Aggregator builds the patch encoder with torch.hub.load("facebookresearch/dinov2", ...), which loads
        # the pretrained DINOv2 weights; for the fully random control that call gets pretrained=False (DINOv2 init).
        # pi3: Pi3(...) builds its encoder with dinov2_vitl14_reg(pretrained=False), so its default init is fully random.
        assert not a.ckpt, "--random_init is for the untrained control only"
        assert a.model == "vggt" or not a.random_keep_dino, "--random_keep_dino is for VGGT only"
        hub_load = torch.hub.load
        if a.model == "vggt" and not a.random_keep_dino:
            torch.hub.load = lambda repo, name, *ar, **kw: hub_load(repo, name, *ar, **{**kw, "pretrained": False})
        try:
            torch.manual_seed(a.random_init)
            if a.model == "vggt":
                from mapanything.models.external.vggt.models.vggt import VGGT
                rnd = VGGT(depth=24, num_heads=16, intermediate_layer_idx=[4, 11, 17, 23]).to(device).eval()
            else:
                from mapanything.models.external.pi3.models.pi3 import Pi3
                rnd = Pi3(pos_type="rope100", decoder_size="large").to(device).eval()      # Pi3Wrapper defaults
                assert rnd.pos_type == model.model.pos_type, (rnd.pos_type, model.model.pos_type)
        finally:
            torch.hub.load = hub_load
        st, sr = model.model.state_dict(), rnd.state_dict()
        assert st.keys() == sr.keys() and all(st[q].shape == sr[q].shape for q in st), "random-init model differs in architecture"
        n_eq = [q for q in st if torch.equal(st[q], sr[q])]
        chk = sum(float(v.double().abs().sum()) for v in sr.values())
        pre = "aggregator.patch_embed." if a.model == "vggt" else "encoder."
        chk_pe = sum(float(v.double().abs().sum()) for q, v in sr.items() if q.startswith(pre))
        print(f"[probe_layers] random init seed {a.random_init} keep_dino {a.random_keep_dino}: {len(sr)} tensors "
              f"({len(n_eq)} equal to the trained ones: {n_eq[:4]}), sum|w| {chk:.6e}, encoder sum|w| {chk_pe:.6e}", flush=True)
        model.model = rnd
        del st, sr
        torch.cuda.empty_cache()
        a.ckpt = f"random_init{'_dinov2' if a.random_keep_dino else ''}_seed{a.random_init}"
    blocks, ps = get_blocks(model, a.model)

    k, n = map(int, a.shard.split("/"))
    seqs = [l.strip() for f in a.seq_list for l in open(f) if l.strip()][k::n]
    if a.limit:
        seqs = seqs[:a.limit]
    gpu = torch.cuda.get_device_name(0)
    print(f"[probe_layers] model={a.model} gpu={gpu} blocks={len(blocks)} patch_start={ps} n_seq={len(seqs)}", flush=True)

    cur = {}

    def hook(idx):
        def f(mod, inp, out):
            x = out[0] if isinstance(out, (tuple, list)) else out
            x = x.detach().float().reshape(cur["S"], -1, x.shape[-1])          # [S, P, C] (B = 1)
            cur["buf"][idx] = torch.stack([x[0, ps:].mean(0), x[0, 0], x[0, 1:ps].mean(0), x[1:, ps:].mean((0, 1))]).half().cpu()
        return f

    handles = [m.register_forward_hook(hook(i)) for i, (_, m, *_) in enumerate(blocks)]
    feats, depth0, conf0, meta = [], [], [], []
    t_start = time.time()
    for i, sd in enumerate(seqs):
        views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
        cur["S"], cur["buf"] = len(views), [None] * len(blocks)
        with torch.no_grad():
            res = model(views)
        assert all(b is not None for b in cur["buf"]), "a hooked block did not run"
        feats.append(torch.stack(cur["buf"]).numpy())
        pc = res[0]["pts3d_cam"][0].float().cpu().numpy()
        pc = pc[0] if pc.ndim == 4 else pc
        c = res[0]["conf"][0].float().cpu().numpy().reshape(pc.shape[:2])
        depth0.append(cv2.resize(pc[..., 2], (74, 74), interpolation=cv2.INTER_AREA).astype(np.float16))
        conf0.append(cv2.resize(c, (74, 74), interpolation=cv2.INTER_AREA).astype(np.float16))
        m = json.load(open(os.path.join(sd, "meta.json")))
        meta.append((sd, m["cls"] if "cls" in m else sd.rstrip("/").split("/")[-3], m["s"], m.get("s_achieved", m["s"]), m["src_scene"]))
        if i % 200 == 0:
            print(f"  {i}/{len(seqs)} {(time.time() - t_start) / (i + 1):.2f}s/seq mem={torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
    for h in handles:
        h.remove()

    os.makedirs(a.out_dir, exist_ok=True)
    of = os.path.join(a.out_dir, f"{a.model}{a.tag}_shard{k}of{n}.npz")
    sd_, cls_, s_, sa_, src_ = zip(*meta)
    np.savez(of, feats=np.stack(feats), blocks=np.array([b[0] for b in blocks]), feat_names=np.array(FEATS),
             depth0=np.stack(depth0), conf0=np.stack(conf0), seq_dir=np.array(sd_), cls=np.array(cls_),
             s=np.array(s_, dtype=np.float32), s_achieved=np.array(sa_, dtype=np.float32), src_scene=np.array(src_),
             gpu=gpu, ckpt=str(a.ckpt), patch_start=ps)
    print(f"[probe_layers] wrote {of} feats {np.stack(feats).shape} in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
