"""P2: sub-patch attention readout by input dithering. The attention map is patch-quantised (14 px); shifting frames
1..S-1 by integer pixel offsets d (frame 0 untouched, replicate border) moves the content against the patch grid, so
re-reading the same heads and subtracting d gives readouts with different quantisation; their mean (or median)
averages the quantisation error out. Offsets: an n x n grid of {0, 14/n, ...} px in x and y (n = --n). The model
geometry saved is the one of the unshifted run. Readout = mean probability map of the --sel heads, 3x3 soft-argmax
(p2_attn_corr.readout), forward-backward check from the unshifted run.
Output per sequence: pos [K, S-1, P, 2] (one per offset, already shifted back), mass [K, S-1, P], offsets [K, 2],
bwd [S-1, P], and the run_models.py fields."""
import argparse, os, time
import numpy as np
import torch
import torch.nn.functional as F
from run_models import MODEL_CONFIG, load_views, focal_from_rays
from p2_attn_corr import patch_attention, readout, PATCH


def shift(img, dx, dy):
    """img [1, 3, H, W]; content moves by (+dx, +dy) px."""
    if dx == 0 and dy == 0:
        return img
    p = F.pad(img, (dx, 0, dy, 0), mode="replicate")
    return p[..., :img.shape[-2], :img.shape[-1]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vggt", choices=["vggt", "pi3"])
    ap.add_argument("--seq_list", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sel", default="15:8"); ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()
    from mapanything.models import init_model_from_config
    device = "cuda"; cfg = MODEL_CONFIG[a.model]
    model = init_model_from_config(a.model, device=device).eval()
    pairs = [tuple(map(int, t.split(":"))) for t in a.sel.split(",") if t]
    layers = sorted({l for l, _ in pairs}); sel = {l: [h for ll, h in pairs if ll == l] for l in layers}
    store, _, ps = patch_attention(model, layers, a.model)
    k_, n_ = map(int, a.shard.split("/"))
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][k_::n_]
    os.makedirs(a.out_dir, exist_ok=True)
    step = PATCH / a.n
    offs = [(int(round(i * step)), int(round(j * step))) for j in range(a.n) for i in range(a.n)]
    print(f"[p2_dither] model={a.model} sel={a.sel} offsets={offs} n_seq={len(seqs)}", flush=True)
    for it, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        of = os.path.join(a.out_dir, key + ".npz")
        if a.skip_existing and os.path.exists(of):
            continue
        views = load_views(sd, cfg["resolution"], cfg["norm_type"], device)
        S = len(views); g = cfg["resolution"] // PATCH; P = g * g
        tok = lambda s: slice(s * (ps + P) + ps, (s + 1) * (ps + P))
        base = [v["img"] for v in views]
        t0 = time.time(); pos_all, mass_all = [], []
        for oi, (dx, dy) in enumerate(offs):
            for s in range(1, S):
                views[s]["img"] = shift(base[s], dx, dy)
            store.clear()
            with torch.no_grad():
                res = model(views)
                A = 0; Ab = 0
                for l in layers:
                    q, k = store[l]; sc = q.shape[-1] ** -0.5
                    A = A + torch.stack([torch.softmax(q[sel[l], tok(0)].float() @ k[sel[l], tok(s)].float().transpose(1, 2) * sc, -1).sum(0)
                                         for s in range(1, S)])
                    if oi == 0:
                        Ab = Ab + torch.stack([torch.softmax(q[sel[l], tok(s)].float() @ k[sel[l], tok(0)].float().transpose(1, 2) * sc, -1).sum(0)
                                               for s in range(1, S)])
                n_sel = sum(len(v) for v in sel.values())
                p_, m_, arg = readout(A / n_sel, g)
                p_ = p_ - torch.tensor([dx, dy], device=device, dtype=p_.dtype)
                pos_all.append(p_.cpu().numpy()); mass_all.append(m_.cpu().numpy())
                if oi == 0:
                    back = (Ab / n_sel).argmax(-1); b = torch.gather(back, 1, arg); qi = torch.arange(P, device=device)
                    bwd = torch.hypot((b // g - qi // g).float(), (b % g - qi % g).float()).cpu().numpy()
                    res0 = res
        for s in range(1, S):
            views[s]["img"] = base[s]
        depth, conf, ct, cq, foc = [], [], [], [], []
        for r in res0:
            pc = r["pts3d_cam"][0].float().cpu().numpy(); pc = pc[0] if pc.ndim == 4 else pc
            depth.append(pc[..., 2].astype(np.float32))
            conf.append(r["conf"][0].float().cpu().numpy().astype(np.float32).reshape(pc.shape[:2]))
            ct.append(r["cam_trans"][0].float().cpu().numpy()); cq.append(r["cam_quats"][0].float().cpu().numpy())
            foc.append(focal_from_rays(r["ray_directions"][0].float().cpu().numpy()))
        np.savez_compressed(of, pos=np.stack(pos_all).astype(np.float16), mass=np.stack(mass_all).astype(np.float16),
                            offsets=np.array(offs), bwd=bwd.astype(np.uint8), sel=a.sel, model=a.model,
                            depth_z=np.stack(depth), conf=np.stack(conf), cam_trans=np.stack(ct), cam_quats=np.stack(cq),
                            focal_px=np.array(foc), res=cfg["resolution"], seq_dir=sd, t=time.time() - t0)
        if it % 25 == 0:
            print(f"  {it}/{len(seqs)} {time.time() - t0:.2f}s", flush=True)
    print("[p2_dither] done", flush=True)


if __name__ == "__main__":
    main()
