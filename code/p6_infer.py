"""P6 (GPU): base pass with Step-1 signal capture, then soft-weighting / hard-rejection configurations per item.

Preprocessing as P2b / P4: VGGT demo loader (square padding to 1024) then bilinear to the model grid (VGGT, pi3: 518;
DA3: 504). Models: vggt (VGGT-1B, bf16 aggregator, fp32 heads), pi3 (bf16; K fitted to its local points), da3
(DA3-GIANT-1.1, use_ray_pose=True, ref_view_strategy="first").

Per frame signals from the base pass (raw; direction is chosen in the analysis):
  external  lap = -log var(Laplacian), bright = -log mean grey (content box of the model input)
  internal  km<l>   log of the head-mean attention mass frame j receives from the patch queries of the other frames
            self<l> log of the mass frame j's patch queries keep on frame j
            ent<l>  mean entropy of frame j's cross-view attention
            pn<l>, sn<l>  mean norm of frame j's patch / special tokens at the block output
            conf    log mean confidence (VGGT depth_conf, pi3 sigmoid(conf), DA3 depth_conf)
            fovdev  |log f_j - median log f| of the predicted focal length
Configurations (--configs, comma list; <score> = gt | lap | bright | ext | <signal> | -<signal> (reversed direction);
ext = max of the robust z-scores of lap and bright, i.e. a frame is as bad as its worse external statistic):
  base
  soft:<score>:a<alpha>[:xre][:l<l0>-<l1>]   bias b_j = -alpha d_j on cross-view keys of frame j, d = norm_score(u)
                                            (gt: d = degraded label); layers l0 <= l < l1 (default all); xre = cross-view
                                            reallocation variant (p6_weight.Weighter)
  reorder:<score>                           base with the least-degraded frame (min badness) moved first (VGGT / DA3
                                            predict in frame 0's coordinates); ':best0' does the same for soft / hard
  soft options: ':pk' bias only the patch tokens of frame j (its camera / register tokens stay unbiased)
  hard:<score>:t<tau> | hard:<score>:k     drop frames with d_j > tau (k: drop exactly the true number of degraded
                                            frames, the k with the largest d); rerun on the kept frames; each dropped frame
                                            is re-registered by a run on kept + {j} whose kept cameras are aligned to the
                                            hard run (rotation mean + scale / offset of the centres)
Output per item and model: <out>/<model>/<item id>.npz with E_<cfg> [S,3,4] w2c, K_base, sig_<name> [S], d_<cfg> [S],
kept_<cfg> [S], fwd_<cfg>, deg [S], and depth_base / depth_<cfg> [S,h/2,w/2] float16 with box for items with GT depth
when --save_depth.
Usage: p6_infer.py --items F.json [...] --model vggt --configs base,soft:gt:a2 --out DIR [--shard k/n] [--split dev]
"""
import argparse, glob, json, os, sys, time, traceback
import numpy as np
import torch
import torch.nn.functional as F

import p2b_geom as G
from p6_weight import Weighter, norm_score, lap_badness, bright_badness

R3D = "<project_root>"
TP = os.path.join(R3D, "code/third_party")
for p in (os.path.join(TP, "vggt"),):
    if p not in sys.path:
        sys.path.insert(0, p)
LOAD = 1024
RES = {"vggt": 518, "pi3": 518, "da3": 504}
SIG_LAYERS = {"vggt": [2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 18, 20, 23], "pi3": [2, 4, 6, 8, 10, 12, 13, 14, 15, 16, 17],
              "da3": None}
DINO_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
DINO_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_inputs(paths, res, device):
    from vggt.utils.load_fn import load_and_preprocess_images_square
    im1024, coords = load_and_preprocess_images_square(paths, LOAD)
    im = F.interpolate(im1024.to(device), size=(res, res), mode="bilinear", align_corners=False).clamp(0, 1)
    return im, coords.numpy()[:, :4].astype(np.float64) * res / LOAD


def half(a):
    S, H, W = a.shape
    return a[:, :H // 2 * 2, :W // 2 * 2].reshape(S, H // 2, 2, W // 2, 2).mean((2, 4)).astype(np.float16)


# ----------------------------------------------------------------------------- models: x [S,3,res,res] -> E, K, D, C

class VGGTM:
    def __init__(self, device):
        from vggt.models.vggt import VGGT
        from safetensors.torch import load_file
        snap = glob.glob(os.path.join(R3D, "hf_cache/hub/models--facebook--VGGT-1B/snapshots/*/model.safetensors"))[0]
        self.model = VGGT(); self.model.load_state_dict(load_file(snap), strict=True)
        self.model = self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, x):
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        m = self.model; xb = x[None]
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            tokens, ps = m.aggregator(xb)
        with torch.cuda.amp.autocast(enabled=False):
            pose_enc = m.camera_head(tokens)[-1]
            depth, dconf = m.depth_head(tokens, images=xb, patch_start_idx=ps)
        E, K = pose_encoding_to_extri_intri(pose_enc, x.shape[-2:])
        return (E[0].double().cpu().numpy(), K[0].double().cpu().numpy(), depth[0, ..., 0].float().cpu().numpy(),
                dconf[0].float().cpu().numpy())


class Pi3M:
    def __init__(self, device):
        sys.path.insert(0, os.path.join(TP, "Pi3"))
        from pi3.models.pi3 import Pi3
        self.model = Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()

    @torch.no_grad()
    def __call__(self, x):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = self.model(x[None])
        c2w = pred["camera_poses"][0].double().cpu().numpy()
        Xc = pred["local_points"][0].double().cpu().numpy()
        if not np.isfinite(Xc).all():
            print(f"    [pi3] non-finite local points: {int((~np.isfinite(Xc)).sum())} values", flush=True)
            return np.full((len(Xc), 3, 4), np.nan), np.full((len(Xc), 3, 3), np.nan), Xc[..., 2].astype(np.float32), \
                torch.sigmoid(pred["conf"][0, ..., 0]).float().cpu().numpy()
        K = np.stack([G.fit_intrinsics(Xc[s]) for s in range(len(Xc))])
        return (np.linalg.inv(c2w)[:, :3], K, Xc[..., 2].astype(np.float32),
                torch.sigmoid(pred["conf"][0, ..., 0]).float().cpu().numpy())


class DA3M:
    def __init__(self, device):
        sys.path.insert(0, os.path.join(TP, "Depth-Anything-3/src"))
        from depth_anything_3.api import DepthAnything3
        self.model = DepthAnything3.from_pretrained("depth-anything/DA3-GIANT-1.1").to(device).eval()

    @torch.no_grad()
    def __call__(self, x):
        xn = ((x - DINO_MEAN.to(x.device)) / DINO_STD.to(x.device))[None]
        out = self.model(image=xn, export_feat_layers=[], use_ray_pose=True, ref_view_strategy="first")
        S, _, H, W = x.shape
        return (out["extrinsics"][0].double().cpu().numpy()[:, :3], out["intrinsics"][0].double().cpu().numpy(),
                out["depth"][0].float().cpu().numpy().reshape(S, H, W),
                out["depth_conf"][0].float().cpu().numpy().reshape(S, H, W))


MODELS = {"vggt": VGGTM, "pi3": Pi3M, "da3": DA3M}


# ----------------------------------------------------------------------------- helpers

def proj_so3(M):
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def align_into(E_ref_kept, E_run_kept, E_run_j):
    """Map pose j of a rerun into the frame of the reference run, using the frames both runs share."""
    Rr = np.transpose(E_ref_kept[:, :3, :3], (0, 2, 1)); Ru = np.transpose(E_run_kept[:, :3, :3], (0, 2, 1))  # c2w rot
    Q = proj_so3(sum(a @ b.T for a, b in zip(Rr, Ru)))
    Cr = -np.einsum("sji,sj->si", E_ref_kept[:, :3, :3], E_ref_kept[:, :3, 3])
    Cu = -np.einsum("sji,sj->si", E_run_kept[:, :3, :3], E_run_kept[:, :3, 3])
    a, b = Cr - Cr.mean(0), (Cu - Cu.mean(0)) @ Q.T
    s = float((a * b).sum() / max((b * b).sum(), 1e-12))
    u = Cr.mean(0) - s * Q @ Cu.mean(0)
    Rj = E_run_j[:3, :3].T; Cj = -E_run_j[:3, :3].T @ E_run_j[:3, 3]
    Rn = Q @ Rj; Cn = s * Q @ Cj + u
    out = np.zeros((3, 4)); out[:, :3] = Rn.T; out[:, 3] = -Rn.T @ Cn
    return out


def parse_cfg(c):
    p = c.split(":")
    cfg = {"name": c, "kind": p[0]}
    if p[0] == "base":
        return cfg
    cfg["score"] = p[1]
    for t in p[2:]:
        if t.startswith("a"):
            cfg["alpha"] = float(t[1:])
        elif t == "xre":
            cfg["mode"] = "xre"
        elif t.startswith("l"):
            l0, l1 = t[1:].split("-"); cfg["layers"] = list(range(int(l0), int(l1)))
        elif t.startswith("t"):
            cfg["tau"] = float(t[1:])
        elif t == "k":
            cfg["oracle_k"] = True
        elif t == "best0":
            cfg["best0"] = True
        elif t == "pk":
            cfg["patch_only"] = True
        else:
            raise ValueError(c)
    return cfg


def ordered(model, x, order):
    """Run on x[order]; outputs back in the given frames' order of `order` (frame-first arrays)."""
    r = model(x[order])
    inv = np.argsort(order)
    return tuple(a[inv] for a in r)


def robust_z(u):
    u = np.asarray(u, np.float64)
    med = np.median(u)
    return (u - med) / max(1.4826 * np.median(np.abs(u - med)), 0.25 * abs(med) + 1e-6)


def badness(score, sig, deg):
    if score == "gt":
        return np.asarray(deg, np.float64)
    if score == "ext":                                  # external: worse of sharpness and brightness, robust z-scores
        return np.maximum(robust_z(sig["lap"]), robust_z(sig["bright"]))
    sgn = -1.0 if score.startswith("-") else 1.0
    return sgn * np.asarray(sig[score.lstrip("-")], np.float64)


def frame_d(score, sig, deg):
    if score == "gt":
        return np.asarray(deg, np.float64)
    if score == "ext":
        return np.clip(badness(score, sig, deg), 0, 4.0) / 4.0
    return norm_score(badness(score, sig, deg))


def signals(name, wt, x, box, base, layers):
    st = wt.stats
    S = x.shape[0]
    sig = {"lap": lap_badness(x, box), "bright": bright_badness(x, box)}
    C = base[3].reshape(S, -1)
    sig["conf"] = np.log(np.clip(C.mean(1), 1e-6, None))
    f = np.log(np.asarray(base[1])[:, [0, 1], [0, 1]].mean(1))
    sig["fovdev"] = np.abs(f - np.median(f))
    for l in layers:
        M = st["M"][l]
        off = ~np.eye(S, dtype=bool)
        sig[f"km{l}"] = np.log(np.array([M[off[:, j], j].mean() for j in range(S)]) + 1e-12)
        sig[f"self{l}"] = np.log(np.diag(M) + 1e-12)
        sig[f"ent{l}"] = st["ent"][l]
        sig[f"pn{l}"] = st["pnorm"][l]
        sig[f"sn{l}"] = st["snorm"][l]
    return sig, {f"M{l}": st["M"][l] for l in layers}


# ----------------------------------------------------------------------------- per item

def run_item(model, wt, name, it, cfgs, device, save_depth):
    x, box = load_inputs(it["paths"], RES[name], device)
    S = x.shape[0]
    P = (x.shape[-1] // 14) * (x.shape[-2] // 14)
    deg = np.asarray(it.get("deg", [0] * S))
    out = {"deg": deg, "box": box, "S": S}
    layers = SIG_LAYERS[name] or list(range(wt.n_layers))
    wt.set(S, P, capture=True)
    torch.cuda.synchronize(); t0 = time.time()
    base = model(x)
    torch.cuda.synchronize(); out["fwd_capture"] = time.time() - t0
    wt.set(S, P)
    sig, Ms = signals(name, wt, x, box, base, layers)
    wt.stats = {}
    for k, v in sig.items():
        out[f"sig_{k}"] = v
    out.update(Ms)
    out["K_base"] = base[1]
    keep_depth = save_depth and it.get("depth") is not None
    for cfg in cfgs:
        c = cfg["name"]
        torch.cuda.synchronize(); t0 = time.time()
        u_all = badness(cfg["score"], sig, deg) if "score" in cfg else np.zeros(S)
        best = int(np.argmin(u_all))
        reord = cfg.get("best0") or cfg["kind"] == "reorder"
        first = lambda idx: ([best] + [i for i in idx if i != best]) if (reord and best in idx) else list(idx)
        if cfg["kind"] == "base":
            E, D = base[0], base[2]
        elif cfg["kind"] == "reorder":                                  # base with the least-degraded frame first
            order = first(range(S))
            r = ordered(model, x, order)
            E, D = r[0], r[2]
            out[f"d_{c}"] = frame_d(cfg["score"], sig, deg)
        elif cfg["kind"] == "soft":
            d = frame_d(cfg["score"], sig, deg)
            out[f"d_{c}"] = d
            order = first(range(S))
            wt.set(S, P, bias=-cfg["alpha"] * d[order], layers=cfg.get("layers"), mode=cfg.get("mode", "plain"),
                   patch_only=cfg.get("patch_only", False))
            r = ordered(model, x, order)
            wt.set(S, P)
            E, D = r[0], r[2]
        else:                                                          # hard rejection
            d = frame_d(cfg["score"], sig, deg) if cfg["score"] != "gt" else deg.astype(float)
            u = badness(cfg["score"], sig, deg) if cfg["score"] != "gt" else deg.astype(float)
            if cfg.get("oracle_k"):
                kd = int(deg.sum())
                drop = set(np.argsort(-u, kind="stable")[:kd].tolist()) if kd else set()
            else:
                drop = set(np.where(d > cfg["tau"])[0].tolist())
            if S - len(drop) < 2:
                drop = set(np.argsort(-u, kind="stable")[:S - 2].tolist())
            kept = [i for i in range(S) if i not in drop]
            out[f"d_{c}"] = d; out[f"kept_{c}"] = np.array([i in kept for i in range(S)])
            kept = first(kept)
            if not drop and kept == list(range(S)):
                E, D = base[0], base[2]
            else:
                r = model(x[kept])
                E = np.zeros((S, 3, 4)); E[kept] = r[0]
                D = np.zeros_like(base[2]); D[kept] = r[2]
                for j in sorted(drop):
                    rr = model(x[kept + [j]])
                    E[j] = align_into(r[0], rr[0][:-1], rr[0][-1])
                    D[j] = rr[2][-1]
        torch.cuda.synchronize(); out[f"fwd_{c}"] = time.time() - t0
        if not np.isfinite(E).all():
            print(f"    non-finite poses in {it['id']} config {c}", flush=True)
        out[f"E_{c}"] = E
        if keep_depth:
            out[f"depth_{c}"] = half(D)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--configs", default="base")
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="")
    ap.add_argument("--ks", default="", help="keep items with these k (comma list)")
    ap.add_argument("--save_depth", action="store_true")
    ap.add_argument("--tag", default="", help="output sub-directory (configs of a later round)")
    ap.add_argument("--gpu", default="", help="required substring of the GPU name (guard)")
    ap.add_argument("--prefix", default="", help="prepended to stored configuration names (e.g. rs = restored inputs)")
    a = ap.parse_args()
    gname = torch.cuda.get_device_name(0)
    if a.gpu and a.gpu not in gname:
        sys.exit(f"[p6] GPU guard: {gname} does not contain {a.gpu}")
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"
    items = [it for f in a.items for it in json.load(open(f))]
    if a.split:
        items = [it for it in items if it.get("split") == a.split]
    if a.ks:
        ks = {int(k) for k in a.ks.split(",")}
        items = [it for it in items if it.get("k") in ks]
    k_, n_ = map(int, a.shard.split("/"))
    items = items[k_::n_][: a.limit or None]
    cfgs = [parse_cfg(c) for c in a.configs.split(",")]
    od = os.path.join(a.out, a.model + (f"_{a.tag}" if a.tag else "")); os.makedirs(od, exist_ok=True)
    t0 = time.time()
    model = MODELS[a.model](device)
    wt = Weighter(a.model, model.model)
    print(f"[p6] model={a.model} loaded {time.time()-t0:.0f}s gpu={gname} items={len(items)} cfgs={len(cfgs)} "
          f"global layers={wt.n_layers}", flush=True)
    for n, it in enumerate(items):
        of = os.path.join(od, it["id"] + ".npz")
        if os.path.exists(of):
            continue
        try:
            o = run_item(model, wt, a.model, it, cfgs, device, a.save_depth)
            ren = lambda k: (k.split("_", 1)[0] + "_" + a.prefix + "|" + k.split("_", 1)[1]
                             if a.prefix and "_" in k and k.split("_", 1)[0] in ("E", "d", "kept", "fwd", "depth") else k)
            np.savez_compressed(of + ".tmp.npz", **{ren(k): v for k, v in o.items()}); os.replace(of + ".tmp.npz", of)
            print(f"  {n}/{len(items)} {it['id']} S={o['S']} cap {o['fwd_capture']:.2f}s "
                  f"cfg {sum(o[f'fwd_{c}'] for c in [cc['name'] for cc in cfgs]):.1f}s "
                  f"mem {torch.cuda.max_memory_allocated()/2**30:.1f}GB {time.time()-t0:.0f}s", flush=True)
        except Exception:
            traceback.print_exc(); print("  FAIL", it["id"], flush=True)
    print("[p6] done", flush=True)


if __name__ == "__main__":
    main()
