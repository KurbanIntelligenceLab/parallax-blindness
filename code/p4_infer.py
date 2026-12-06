"""P4 (GPU): reference-frame sweep for order-dependent feed-forward models.

For every item (P2b item lists) and every reference r in 0..S-1 the model is run on the order [r] + the other frames in
their original order (pi3 Table 6 protocol: each frame first in turn; DA3's own reorder_by_reference uses the same
order). Outputs are put back in the original frame order, so ref r = 0 is the base (identity order) run.

Preprocessing (as P2b): VGGT demo loader (square padding, 1024) then bilinear to the model resolution.
Models: vggt (own repo, bf16 aggregator, fp32 heads), da3 (DA3-GIANT-1.1, use_ray_pose=True, ref_view_strategy="first"
so the sweep controls the reference; DA3's default "saddle_balanced" pick is recorded as a selector), mapa (MapAnything,
facebook/map-anything, infer() as run_models.py), cut3r (ext_models, revisit 2), pi3 (order-invariant context).
K for MapAnything-format outputs (mapa, cut3r) and pi3: least-squares fit to the model's own camera points.

Per item and model: <out>/<model>/<item id>.npz with
  refs [R]; E [R,S,3,4] w2c; K [R,S,3,3] (model grid); depth, conf [R,S,h/2,w/2] float16 (2x2 average; omitted for
  pose-only items, which keep depth_lo / conf_lo [R,S,res//4,res//4] (adaptive average) and conf_mean [R,S]); box [S,4] content box on the model grid; res; fwd_s [R]
  selectors (from the base run, r = 0):
    vggt  attn [L,S,S]: mean over heads and over (subsampled) query patches of frame a of the global-attention mass on
          the patch tokens of frame b, layers ATT_LAYERS (row a, column b); attnm [L,S,S]: same, the P2 matching heads only
    da3   da3_pick: DA3's saddle_balanced reference (computed from the per-frame tokens before the first global layer,
          which do not depend on the order)
Usage: p4_infer.py --items F.json [...] --out DIR --model vggt|da3|mapa|cut3r|pi3 [--shard k/n] [--limit N] [--max_refs R]
"""
import argparse, json, os, sys, time, traceback
import numpy as np
import torch
import torch.nn.functional as F

import p2b_geom as G

R3D = "<project_root>"
TP = os.path.join(R3D, "code/third_party")
for p in (os.path.join(TP, "vggt"),):
    if p not in sys.path:
        sys.path.insert(0, p)
LOAD = 1024
RES = {"vggt": 518, "pi3": 518, "mapa": 518, "da3": 504, "cut3r": 512}
ATT_LAYERS = [4, 8, 10, 12, 14, 16, 20]
MATCH_HEADS = {13: [2, 15], 14: [4, 10], 15: [8], 12: [12], 16: []}   # P2 / P3 matching heads (global layers)
DINO_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DINO_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_inputs(paths, res, device):
    from vggt.utils.load_fn import load_and_preprocess_images_square
    im1024, coords = load_and_preprocess_images_square(paths, LOAD)
    im = F.interpolate(im1024.to(device), size=(res, res), mode="bilinear", align_corners=False).clamp(0, 1)
    return im, coords.numpy()[:, :4].astype(np.float64) * res / LOAD


def half(a):
    """[S,H,W] -> [S,H/2,W/2] float16 by 2x2 averaging (H, W even)."""
    S, H, W = a.shape
    return a.reshape(S, H // 2, 2, W // 2, 2).mean((2, 4)).astype(np.float16)


def ma_to_np(res, fit_k=True):
    """MapAnything-format per-view outputs -> E [S,3,4] w2c, K [S,3,3], depth [S,H,W], conf [S,H,W]."""
    from mapanything.models.external.vggt.utils.rotation import quat_to_mat
    E, K, D, C = [], [], [], []
    for r in res:
        pc = r["pts3d_cam"][0].float().cpu().numpy()
        if pc.ndim == 4:
            pc = pc[0]
        R = quat_to_mat(r["cam_quats"][0:1].float().cpu())[0].double().numpy()
        t = r["cam_trans"][0].double().cpu().numpy().reshape(3)
        c2w = np.eye(4); c2w[:3, :3] = R; c2w[:3, 3] = t
        E.append(np.linalg.inv(c2w)[:3])
        K.append(G.fit_intrinsics(pc.astype(np.float64)))
        D.append(pc[..., 2])
        c = r.get("conf")
        C.append(c[0].float().cpu().numpy().reshape(pc.shape[:2]) if c is not None else np.ones(pc.shape[:2], np.float32))
    return np.stack(E), np.stack(K), np.stack(D).astype(np.float32), np.stack(C).astype(np.float32)


# ----------------------------------------------------------------------------- models (x [S,3,res,res] in [0,1])

class VGGTM:
    order_free = False

    def __init__(self, device):
        from vggt.models.vggt import VGGT
        from safetensors.torch import load_file
        import glob
        snap = glob.glob(os.path.join(R3D, "hf_cache/hub/models--facebook--VGGT-1B/snapshots/*/model.safetensors"))[0]
        self.model = VGGT(); self.model.load_state_dict(load_file(snap), strict=True)
        self.model = self.model.to(device).eval()
        self.store = {}
        agg = self.model.aggregator
        for li in ATT_LAYERS:
            self._hook(li, agg.global_blocks[li].attn)
        self.ps = agg.patch_start_idx
        self.record = False

    def _hook(self, li, attn):
        store = self.store

        def fwd(x, pos=None):                                   # Attention.forward of VGGT plus a q, k stash
            B, N, C = x.shape
            qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = attn.q_norm(q), attn.k_norm(k)
            if attn.rope is not None:
                q = attn.rope(q, pos); k = attn.rope(k, pos)
            if self.record:
                store[li] = (q[0].detach(), k[0].detach())
            x = F.scaled_dot_product_attention(q, k, v)
            return attn.proj_drop(attn.proj(x.transpose(1, 2).reshape(B, N, C)))
        attn.forward = fwd

    @torch.no_grad()
    def attn_matrix(self, S, qstep=3):
        """[L,S,S] mean attention mass from frame a's patch queries onto frame b's patch tokens (all heads; matching heads)."""
        out, outm = [], []
        for li in ATT_LAYERS:
            q, k = self.store[li]                                # [H, N, d]
            H, N, d = q.shape; T = N // S; P = T - self.ps
            M = torch.zeros(H, S, S, device=q.device)
            for a in range(S):
                qa = q[:, a * T + self.ps:(a + 1) * T:qstep].float()
                A = torch.softmax(qa @ k.float().transpose(1, 2) * d ** -0.5, -1)          # [H, Q, N]
                A = A.reshape(H, -1, S, T)[..., self.ps:].sum(-1).mean(1)                   # [H, S]
                M[:, a] = A
            out.append(M.mean(0).cpu().numpy())
            hs = MATCH_HEADS.get(li, [])
            outm.append(M[hs].mean(0).cpu().numpy() if hs else np.full((S, S), np.nan, np.float32))
        self.store.clear()
        return np.stack(out), np.stack(outm)

    @torch.no_grad()
    def __call__(self, x, base=False):
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        m = self.model; xb = x[None]; extra = {}
        self.record = base
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            tokens, ps = m.aggregator(xb)
        self.record = False
        with torch.cuda.amp.autocast(enabled=False):
            pose_enc = m.camera_head(tokens)[-1]
            depth, dconf = m.depth_head(tokens, images=xb, patch_start_idx=ps)
        E, K = pose_encoding_to_extri_intri(pose_enc, x.shape[-2:])
        if base:
            extra["attn"], extra["attnm"] = self.attn_matrix(x.shape[0])
        return (E[0].double().cpu().numpy(), K[0].double().cpu().numpy(), depth[0, ..., 0].float().cpu().numpy(),
                dconf[0].float().cpu().numpy(), extra)


class DA3M:
    order_free = False

    def __init__(self, device):
        sys.path.insert(0, os.path.join(TP, "Depth-Anything-3/src"))
        import depth_anything_3.model.dinov2.vision_transformer as vt
        from depth_anything_3.api import DepthAnything3
        self.model = DepthAnything3.from_pretrained("depth-anything/DA3-GIANT-1.1").to(device).eval()
        orig, self.pick = vt.select_reference_view, None

        def sel(x, strategy="saddle_balanced"):                 # record DA3's own pick; obey the requested strategy
            self.pick = int(orig(x, strategy="saddle_balanced")[0])
            return orig(x, strategy=strategy)
        vt.select_reference_view = sel

    @torch.no_grad()
    def __call__(self, x, base=False):
        self.pick = -1
        xn = ((x - DINO_MEAN.to(x.device)) / DINO_STD.to(x.device))[None]
        out = self.model(image=xn, export_feat_layers=[], use_ray_pose=True, ref_view_strategy="first")
        S, _, H, W = x.shape
        E = out["extrinsics"][0].double().cpu().numpy()[:, :3]
        K = out["intrinsics"][0].double().cpu().numpy()
        D = out["depth"][0].float().cpu().numpy().reshape(S, H, W)
        C = out["depth_conf"][0].float().cpu().numpy().reshape(S, H, W)
        return E, K, D, C, ({"da3_pick": self.pick} if base else {})


class MapaM:
    order_free = False

    def __init__(self, device):
        from mapanything.models import MapAnything
        self.model = MapAnything.from_pretrained("facebook/map-anything").to(device).eval()

    @torch.no_grad()
    def __call__(self, x, base=False):
        xn = (x - DINO_MEAN.to(x.device)) / DINO_STD.to(x.device)
        S, _, H, W = x.shape
        views = [{"img": xn[i:i + 1], "true_shape": np.array([[H, W]]), "idx": [i], "instance": [str(i)],
                  "data_norm_type": ["dinov2"]} for i in range(S)]
        res = self.model.infer(views, memory_efficient_inference=False, use_amp=True, amp_dtype="bf16",
                               apply_mask=False, mask_edges=False, apply_confidence_mask=False)
        return (*ma_to_np(res), {})


class Cut3rM:
    order_free = False

    def __init__(self, device):
        from ext_models import load_ext_model
        self.model = load_ext_model("cut3r", device)

    @torch.no_grad()
    def __call__(self, x, base=False):
        S, _, H, W = x.shape
        xn = (x - 0.5) / 0.5
        views = [{"img": xn[i:i + 1], "true_shape": np.array([[H, W]]), "idx": [i], "instance": [str(i)],
                  "data_norm_type": ["dust3r"]} for i in range(S)]
        return (*ma_to_np(self.model(views)), {})


class Pi3M:
    order_free = True

    def __init__(self, device):
        sys.path.insert(0, os.path.join(TP, "Pi3"))
        from pi3.models.pi3 import Pi3
        self.model = Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()

    @torch.no_grad()
    def __call__(self, x, base=False):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = self.model(x[None])
        c2w = pred["camera_poses"][0].double().cpu().numpy()
        Xc = pred["local_points"][0].double().cpu().numpy()
        K = np.stack([G.fit_intrinsics(Xc[s]) for s in range(len(Xc))])
        return (np.linalg.inv(c2w)[:, :3], K, Xc[..., 2].astype(np.float32),
                torch.sigmoid(pred["conf"][0, ..., 0]).float().cpu().numpy(), {})


MODELS = {"vggt": VGGTM, "da3": DA3M, "mapa": MapaM, "cut3r": Cut3rM, "pi3": Pi3M}


def run_item(model, it, res, device, max_refs=0):
    x, box = load_inputs(it["paths"], res, device)
    S = x.shape[0]
    refs = list(range(S)) if not max_refs else list(range(min(S, max_refs)))
    E, K, D, C, T = [], [], [], [], []
    extra = {}
    for r in refs:
        order = [r] + [i for i in range(S) if i != r]
        inv = np.argsort(order)
        torch.cuda.synchronize(); t0 = time.time()
        e, k, d, c, ex = model(x[order], base=(r == 0))
        torch.cuda.synchronize(); T.append(time.time() - t0)
        if r == 0:
            extra = ex
        E.append(e[inv]); K.append(k[inv]); D.append(d[inv]); C.append(c[inv])
    out = {"refs": np.array(refs), "E": np.stack(E), "K": np.stack(K), "box": box, "res": res, "fwd_s": np.array(T), "S": S}
    if it.get("depth") is not None:
        out["depth"] = np.stack([half(d) for d in D]); out["conf"] = np.stack([half(c) for c in C])
    else:                                                     # pose-only: mean confidence per view + 1/4-res depth
        out["conf_mean"] = np.stack([c.reshape(S, -1).mean(1) for c in C])
        lo = lambda a: F.adaptive_avg_pool2d(torch.from_numpy(a)[:, None], (res // 4, res // 4))[:, 0].numpy().astype(np.float16)
        out["depth_lo"] = np.stack([lo(d) for d in D]); out["conf_lo"] = np.stack([lo(c) for c in C])
    out.update({k: np.asarray(v) for k, v in extra.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max_refs", type=int, default=0)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    items = [it for f in a.items for it in json.load(open(f))]
    k_, n_ = map(int, a.shard.split("/"))
    items = items[k_::n_][: a.limit or None]
    od = os.path.join(a.out, a.model); os.makedirs(od, exist_ok=True)
    t0 = time.time()
    model = MODELS[a.model](device)
    print(f"[p4] model={a.model} loaded {time.time()-t0:.0f}s gpu={torch.cuda.get_device_name(0)} items={len(items)}", flush=True)
    for n, it in enumerate(items):
        of = os.path.join(od, it["id"] + ".npz")
        if os.path.exists(of):
            continue
        try:
            o = run_item(model, it, RES[a.model], device, a.max_refs)
            np.savez_compressed(of + ".tmp.npz", **o); os.replace(of + ".tmp.npz", of)
            print(f"  {n}/{len(items)} {it['id']} S={o['S']} fwd {o['fwd_s'].mean():.2f}s "
                  f"mem {torch.cuda.max_memory_allocated()/2**30:.1f}GB {time.time()-t0:.0f}s", flush=True)
        except Exception:
            traceback.print_exc(); print("  FAIL", it["id"], flush=True)
    print("[p4] done", flush=True)


if __name__ == "__main__":
    main()
