"""P2: cross-view correspondences read out of a model's own global attention (training-free). Models: VGGT, pi3.

Question: VGGT's mid-layer global-attention heads match patches across views (Bratulic et al., arXiv 2512.11508). Do
these internal matches carry the parallax that the depth head ignores on flat prints? This script runs VGGT exactly as
run_models.py does (MapAnything wrapper, same inputs) and, inside the same forward pass, captures q and k (after
qk-norm and RoPE) of the global-attention blocks. For every frame-0 patch query and every other frame k it forms the
head's attention over the patch tokens of frame k (the global softmax restricted to frame k, i.e. renormalised there)
and reads a correspondence: the argmax patch, refined by a soft-argmax over the 3x3 patch window around it.
The blocks' own outputs are untouched (the captured forward is the original code), so depth / cameras are the model's.

Readouts per (layer, head) and the head-mean map of each layer (index H = n_heads):
  pos  [L, H+1, K, P, 2]  sub-patch position in frame k, pixels of the model image (518 grid; patch centre j*14+6.5)
  mass [L, H+1, K, P]     attention mass of the 3x3 window (renormalised over frame k): match confidence
  bwd  [L, H+1, K, P]     forward-backward check: frame-k argmax patch -> its own argmax in frame 0, distance in patches
Mode --heads all stores every head of every layer (dev subset, head selection); --sel "L:h,L:h,..." stores only the
combined map of the selected heads (mean of their probabilities) as one readout (full sets).

Models (--model): vggt (24 global blocks = aggregator.global_blocks, layer index = global block index) and pi3
(36 decoder blocks, odd = global attention; layer index = global block index 0..17, i.e. decoder block 2*l+1). Both
put 5 special tokens before the 37x37 patch tokens of every frame at 518 px. pi3 has no reference frame: the readout
still uses frame 0 as the query frame.

Interface (stable; imported by p2b_*.py): patch_attention(model, layers, name) -> (store, origs, patch_start_idx),
store[l] = (q, k) [H, N, d] of the last forward; correspondences(q, k, ps, P, S, g, sel=None) -> pos, mass, bwd;
readout(A, g); window(A, arg, g). CLI as below; output npz fields: pos, mass, bwd (+ win5, arg with --heads sel),
layers, sel, model, depth_z, conf, cam_trans, cam_quats, focal_px, res, seq_dir, gpu, t_model, t_read.

Model outputs are saved as in run_models.py (depth_z, conf, cam_trans, cam_quats, focal_px, res) so refine_ba's
hypothesis machinery can be driven by the internal correspondences offline.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn.functional as F

from run_models import MODEL_CONFIG, load_views, focal_from_rays

PATCH = 14


def patch_attention(model, layers, name="vggt"):
    """Wrap the global-attention blocks' Attention.forward to stash q, k (B=1) of the given layers; returns a dict."""
    store = {}
    if name == "pi3":
        from torch.nn.attention import sdpa_kernel, SDPBackend

        def make_pi3(li, attn):
            orig = attn.forward

            def fwd(x, attn_bias=None, xpos=None):                         # FlashAttentionRope.forward, plus the stash
                B, N, C = x.shape
                qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, C // attn.num_heads).transpose(1, 3)
                q, k, v = [qkv[:, :, i] for i in range(3)]
                q, k = attn.q_norm(q).to(v.dtype), attn.k_norm(k).to(v.dtype)
                if attn.rope is not None:
                    q = attn.rope(q, xpos); k = attn.rope(k, xpos)
                store[li] = (q[0].detach(), k[0].detach())
                if q.dtype == torch.bfloat16:
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        x = F.scaled_dot_product_attention(q, k, v)
                else:
                    with sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):
                        x = F.scaled_dot_product_attention(q, k, v)
                x = x.transpose(1, 2).reshape([B, N, C])
                return attn.proj_drop(attn.proj(x))
            attn.forward = fwd
            return orig
        dec = model.model.decoder
        return store, {li: make_pi3(li, dec[2 * li + 1].attn) for li in layers}, model.model.patch_start_idx
    agg = model.model.aggregator

    def make(li, attn):
        orig = attn.forward

        def fwd(x, pos=None):
            B, N, C = x.shape
            qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = attn.q_norm(q), attn.k_norm(k)
            if attn.rope is not None:
                q = attn.rope(q, pos); k = attn.rope(k, pos)
            store[li] = (q[0].detach(), k[0].detach())                     # [H, N, d]
            x = F.scaled_dot_product_attention(q, k, v)
            x = x.transpose(1, 2).reshape(B, N, C)
            return attn.proj_drop(attn.proj(x))
        attn.forward = fwd
        return orig

    origs = {li: make(li, agg.global_blocks[li].attn) for li in layers}
    return store, origs, agg.patch_start_idx


def readout(A, g):
    """A [M, Q, g*g] probabilities over frame-k patches (rows sum to 1) -> pos [M,Q,2] px, mass [M,Q], arg [M,Q]."""
    M, Q, _ = A.shape
    A2 = A.reshape(M * Q, 1, g, g)
    arg = A.argmax(-1)
    ai, aj = (arg // g).reshape(-1), (arg % g).reshape(-1)
    pad = F.pad(A2, (1, 1, 1, 1))
    di = torch.arange(-1, 2, device=A.device)
    ii = (ai[:, None, None] + 1 + di[None, :, None]).expand(-1, 3, 3)
    jj = (aj[:, None, None] + 1 + di[None, None, :]).expand(-1, 3, 3)
    w = pad[torch.arange(M * Q, device=A.device)[:, None, None], 0, ii, jj]          # [MQ, 3, 3]
    ms = w.sum((1, 2)).clamp_min(1e-12)
    ci = ai.float() + (w.sum(2) * di[None].float()).sum(1) / ms
    cj = aj.float() + (w.sum(1) * di[None].float()).sum(1) / ms
    pos = torch.stack([cj * PATCH + (PATCH - 1) / 2, ci * PATCH + (PATCH - 1) / 2], -1)
    return pos.reshape(M, Q, 2), ms.reshape(M, Q), arg


def window(A, arg, g, r=2):
    """(2r+1)^2 attention window around the argmax patch: A [M, Q, g*g], arg [M, Q] -> [M, Q, 2r+1, 2r+1] (0 outside)."""
    M, Q, _ = A.shape
    pad = F.pad(A.reshape(M * Q, g, g), (r, r, r, r))
    ai, aj = (arg // g).reshape(-1), (arg % g).reshape(-1)
    d = torch.arange(-r, r + 1, device=A.device)
    ii = (ai[:, None, None] + r + d[None, :, None]).expand(-1, 2 * r + 1, 2 * r + 1)
    jj = (aj[:, None, None] + r + d[None, None, :]).expand(-1, 2 * r + 1, 2 * r + 1)
    return pad[torch.arange(M * Q, device=A.device)[:, None, None], ii, jj].reshape(M, Q, 2 * r + 1, 2 * r + 1)


def correspondences(q, k, ps, P, S, g, sel=None):
    """q, k [H, N, d] of one layer -> readouts for frame-0 patch queries into frames 1..S-1.
    sel: list of head indices to combine (mean of probabilities) -> one readout; None: every head + head mean."""
    H, N, d = q.shape
    scale = d ** -0.5
    tok = lambda s: slice(s * (ps + P) + ps, (s + 1) * (ps + P))          # patch tokens of frame s
    q0 = q[:, tok(0)].float()
    outs = []
    for s in range(1, S):
        ks = k[:, tok(s)].float()
        A = torch.softmax(q0 @ ks.transpose(1, 2) * scale, -1)            # [H, P, P] (global softmax renormalised to frame s)
        Ab = torch.softmax(q[:, tok(s)].float() @ k[:, tok(0)].float().transpose(1, 2) * scale, -1)
        if sel is None:
            A = torch.cat([A, A.mean(0, keepdim=True)]); Ab = torch.cat([Ab, Ab.mean(0, keepdim=True)])
        else:
            A = A[sel].mean(0, keepdim=True); Ab = Ab[sel].mean(0, keepdim=True)
        pos, mass, arg = readout(A, g)
        back = Ab.argmax(-1)                                               # [M, P]: frame-s patch -> frame-0 patch
        b = torch.gather(back, 1, arg)                                     # where the matched patch points back to
        qi = torch.arange(P, device=q.device)
        bwd = torch.hypot((b // g - qi // g).float(), (b % g - qi % g).float())
        outs.append((pos, mass, bwd))
    pos = torch.stack([o[0] for o in outs], 1); mass = torch.stack([o[1] for o in outs], 1)
    bwd = torch.stack([o[2] for o in outs], 1)
    return pos, mass, bwd                                                  # [M, S-1, P, 2], [M, S-1, P], [M, S-1, P]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3"])
    ap.add_argument("--seq_list", required=True, nargs="+")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--heads", default="all", choices=["all", "sel"])
    ap.add_argument("--sel", default="", help='selected heads "L:h,L:h" (with --heads sel)')
    ap.add_argument("--layers", default="", help="comma list of global layers (default: all 24 with --heads all)")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()

    from mapanything.models import init_model_from_config
    device = "cuda"
    cfg = MODEL_CONFIG[a.model]
    model = init_model_from_config(a.model, device=device).eval()
    nL = len(model.model.aggregator.global_blocks) if a.model == "vggt" else len(model.model.decoder) // 2
    if a.heads == "sel":
        pairs = [tuple(map(int, t.split(":"))) for t in a.sel.split(",") if t]
        layers = sorted({l for l, _ in pairs})
        sel = {l: [h for ll, h in pairs if ll == l] for l in layers}
    else:
        layers = [int(t) for t in a.layers.split(",")] if a.layers else list(range(nL))
        sel = None
    store, _, ps = patch_attention(model, layers, a.model)
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for f in a.seq_list for l in open(f) if l.strip()][k_::n_]
    if a.limit:
        seqs = seqs[:a.limit]
    os.makedirs(a.out_dir, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    print(f"[p2_attn_corr] model={a.model} gpu={gpu} layers={layers} heads={a.heads} sel={a.sel} n_seq={len(seqs)}", flush=True)
    t_start = time.time()
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(a.out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
        S = len(views); g = cfg["resolution"] // PATCH; P = g * g
        store.clear()
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            res = model(views)
            torch.cuda.synchronize(); t_model = time.time() - t0
            if sel is None:
                R = [correspondences(*store[l], ps, P, S, g) for l in layers]
                pos = torch.stack([r[0] for r in R]); mass = torch.stack([r[1] for r in R]); bwd = torch.stack([r[2] for r in R])
            else:
                # combined map over the selected heads of all selected layers (mean of probabilities, layer by layer
                # then averaged): one readout
                acc = None
                for l in layers:
                    q, k = store[l]
                    H = q.shape[0]
                    tok = lambda s: slice(s * (ps + P) + ps, (s + 1) * (ps + P))
                    A = torch.stack([torch.softmax(q[sel[l], tok(0)].float() @ k[sel[l], tok(s)].float().transpose(1, 2)
                                                   * q.shape[-1] ** -0.5, -1).sum(0) for s in range(1, S)])
                    Ab = torch.stack([torch.softmax(q[sel[l], tok(s)].float() @ k[sel[l], tok(0)].float().transpose(1, 2)
                                                    * q.shape[-1] ** -0.5, -1).sum(0) for s in range(1, S)])
                    acc = (A, Ab) if acc is None else (acc[0] + A, acc[1] + Ab)
                n_sel = sum(len(v) for v in sel.values())
                A, Ab = acc[0] / n_sel, acc[1] / n_sel                        # [S-1, P, P]
                p_, m_, arg = readout(A, g)
                win = window(A, arg, g)[None]                                   # [1, S-1, P, 5, 5]
                argk = arg[None]
                back = Ab.argmax(-1); b = torch.gather(back, 1, arg); qi = torch.arange(P, device=device)
                bw_ = torch.hypot((b // g - qi // g).float(), (b % g - qi % g).float())
                pos, mass, bwd = p_[None, None], m_[None, None], bw_[None, None]  # [1, 1, S-1, P, ...]
        torch.cuda.synchronize(); t_read = time.time() - t0 - t_model
        depth, conf, ct, cq, foc = [], [], [], [], []
        for r in res:
            pc = r["pts3d_cam"][0].float().cpu().numpy()
            pc = pc[0] if pc.ndim == 4 else pc
            depth.append(pc[..., 2].astype(np.float32))
            conf.append(r["conf"][0].float().cpu().numpy().astype(np.float32).reshape(pc.shape[:2]))
            ct.append(r["cam_trans"][0].float().cpu().numpy()); cq.append(r["cam_quats"][0].float().cpu().numpy())
            foc.append(focal_from_rays(r["ray_directions"][0].float().cpu().numpy()))
        extra = {} if sel is None else {"win5": win.half().cpu().numpy(), "arg": argk.to(torch.int16).cpu().numpy()}
        np.savez_compressed(of, **extra, pos=pos.half().cpu().numpy(), mass=mass.half().cpu().numpy(),
                            bwd=bwd.to(torch.uint8).cpu().numpy(), layers=np.array(layers), sel=a.sel, model=a.model,
                            depth_z=np.stack(depth), conf=np.stack(conf), cam_trans=np.stack(ct), cam_quats=np.stack(cq),
                            focal_px=np.array(foc), res=cfg["resolution"], seq_dir=sd, gpu=gpu,
                            t_model=t_model, t_read=t_read)
        if i % 25 == 0:
            print(f"  {i}/{len(seqs)} {key[-60:]} model {t_model:.2f}s readout {t_read:.2f}s "
                  f"avg {(time.time() - t_start) / (i + 1):.2f}s/seq mem={torch.cuda.max_memory_allocated()/2**30:.1f}GB", flush=True)
    print("[p2_attn_corr] done", flush=True)


if __name__ == "__main__":
    main()
