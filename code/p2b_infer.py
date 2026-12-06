"""P2b (GPU): one pass per item that stores everything the Method-2 harness needs, for VGGT and pi3.

Input preprocessing for every model and every benchmark: VGGT demo loader (load_and_preprocess_images_square: centre
padding to a square, bicubic to 1024) then bilinear to 518 x 518 (demo_colmap.run_VGGT). One preprocessing for all
models keeps the official VGGT + BA pipeline (which needs it) paired with every other variant. Model grid = 518 x 518.

Per item and model (npz in --out/<model>/<item id>.npz):
  base     E [S,3,4] (w2c), K [S,3,3], depth [S,518,518], conf (VGGT depth_conf; pi3 sigmoid(conf)), points (VGGT point
           head / pi3 points, world frame of the model) -- float16 maps.
           pi3 has no K: fitted per view to its own local points (p2b_geom.fit_intrinsics).
  reorder  ReVar3R-style dispersion over 5 input orders (identity + 4 random orders with distinct first frames; seeded):
           u_var = per-pixel std of log depth after one median scale per order and frame; ens_depth = per-pixel median
           over the 5 orders; pair_var [n_pairs] = mean over orders of max(rotation, translation-direction) deviation of
           the relative pose from the base order's.
  raft     RAFT-large (torchvision C_T_SKHT_V2) on the 518 images (replicate-padded to 520), forward-backward check of
           refine_mc.Flow (|fw + bw| < 1 + 0.05 |fw|). Dense self-check of every frame i against its J = 2 partners (the
           frames with the smallest predicted relative rotation): maps raft_px = median_j |r|; raft_ld = |dlog_hat| and
           raft_perp = r_perp at the partner with the largest depth sensitivity |s|; raft_s = that |s| (NaN = no valid
           measurement). Pair features for every pair (i, j) with flow: median Sampson distance under the model's own F,
           share of Sampson > 2 px, median |r|. BA tracks: query frames Q (all frames if S <= 10, else 5 evenly spaced),
           query points = patch centres inside the image, positions p + flow, valid = fb check.
  track    (VGGT only; internal readout from the SAME forward pass) VGGT's tracking head. Its feature maps are computed
           once; the tracker is called once per query frame f with the frame axis permuted so that f comes first (the
           tracker reads query features from frame 0; there is no time embedding). Query points = patch centres; the
           same self-check (maps at the grid: trk_px, trk_ld, trk_perp, trk_s), pair features and BA tracks (Q frames).
  vggsfm   (VGGT only, --vggsfm) the official demo tracks (predict_tracks: aliked+sp, 4096 query points, 8 query frames,
           fine tracking, VGGT depth_conf > 1.2 filter; vggt_ba_baseline.setup_env), in 1024 px coordinates, with the
           query frame / pixel of every track (recovered by passing a coordinate grid as points_3d). pi3 + BA reuses them.
Usage: p2b_infer.py --items F.json [F2.json ...] --out DIR --model vggt|pi3 [--shard k/n] [--vggsfm] [--limit N]
"""
import argparse, json, os, sys, time, traceback, zlib
import numpy as np
import torch
import torch.nn.functional as F

import p2b_geom as G

R = "<project_root>"
VGGT_REPO = os.path.join(R, "code/third_party/vggt")
PI3_REPO = os.path.join(R, "code/third_party/Pi3")
for p in (VGGT_REPO,):
    if p not in sys.path:
        sys.path.insert(0, p)
RES, LOAD = 518, 1024
PATCH = 14
N_PERM = 5
J_PARTNERS = 2
ATT_HEADS = "15:8,14:10,14:4,13:15,13:2"     # P2 step 1: the five best single heads on dev (P2_attention_parallax.md)


# ----------------------------------------------------------------------------- inputs

def load_inputs(paths, device):
    from vggt.utils.load_fn import load_and_preprocess_images_square
    im1024, coords = load_and_preprocess_images_square(paths, LOAD)
    im1024 = im1024.to(device)
    im = F.interpolate(im1024, size=(RES, RES), mode="bilinear", align_corners=False)
    box = coords.numpy()[:, :4].astype(np.float64) * RES / LOAD                  # content box in model-grid units
    return im1024, im, coords.numpy().astype(np.float64), box


def content_mask(box, margin=1.0):
    ys, xs = np.mgrid[0:RES, 0:RES]
    return np.stack([(xs >= b[0] + margin) & (xs <= b[2] - 1 - margin) & (ys >= b[1] + margin) & (ys <= b[3] - 1 - margin)
                     for b in box])


def grid_points(b):
    c = np.arange(PATCH / 2 - 0.5, RES, PATCH)
    xs, ys = np.meshgrid(c, c)
    m = (xs >= b[0] + 1) & (xs <= b[2] - 2) & (ys >= b[1] + 1) & (ys <= b[3] - 2)
    return np.stack([xs[m], ys[m]], 1)


def query_frames(S):
    return list(range(S)) if S <= 10 else sorted(set(np.linspace(0, S - 1, 5).round().astype(int).tolist()))


# ----------------------------------------------------------------------------- models

class VGGTModel:
    name = "vggt"

    def __init__(self, device, att_heads=""):
        from vggt.models.vggt import VGGT
        from safetensors.torch import load_file
        import glob
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        snap = glob.glob(os.path.join(R, "hf_cache/hub/models--facebook--VGGT-1B/snapshots/*/model.safetensors"))[0]
        self.weights = snap
        self.model = VGGT(); self.model.load_state_dict(load_file(snap), strict=True)
        self.model = self.model.to(device).eval()
        self.dtype = torch.bfloat16
        self.att_sel = {}
        if att_heads:
            # Pilot 2's readout (p2_attn_corr.py, imported unchanged): q, k of the selected global layers are captured
            # inside the normal forward (outputs unchanged); combined map = mean of the selected heads' probabilities.
            from types import SimpleNamespace
            from p2_attn_corr import patch_attention
            pairs = [tuple(map(int, t.split(":"))) for t in att_heads.split(",") if t]
            self.att_sel = {l: [h for ll, h in pairs if ll == l] for l in sorted({l for l, _ in pairs})}
            self.att_store, _, self.att_ps = patch_attention(SimpleNamespace(model=self.model), list(self.att_sel))

    @torch.no_grad()
    def attention_tracks(self, store, S, grids):
        """Attention correspondences from every frame f to every frame k (p2_attn_corr.readout: argmax patch + 3x3
        soft-argmax; window mass = score). valid = forward-backward check <= 1 patch and mass >= the median mass of the
        (f, k) query set (Pilot 2's "conf50")."""
        from p2_attn_corr import readout
        g = RES // PATCH; P = g * g; ps = self.att_ps
        tok = lambda s: slice(s * (ps + P) + ps, (s + 1) * (ps + P))
        n_sel = sum(len(v) for v in self.att_sel.values())

        def amap(a, b):
            acc = None
            for l, hs in self.att_sel.items():
                q, k = store[l]
                A = torch.softmax(q[hs, tok(a)].float() @ k[hs, tok(b)].float().transpose(1, 2) * q.shape[-1] ** -0.5, -1).sum(0)
                acc = A if acc is None else acc + A
            return acc / n_sel
        out = {}
        for f in range(S):
            gp = grids[f]
            idx = (np.round((gp[:, 1] - (PATCH - 1) / 2) / PATCH) * g + np.round((gp[:, 0] - (PATCH - 1) / 2) / PATCH)).astype(int)
            pos = np.zeros((S, len(gp), 2), np.float32); sc = np.ones((S, len(gp)), np.float32); val = np.zeros((S, len(gp)), bool)
            pos[f] = gp; val[f] = True
            for k in range(S):
                if k == f:
                    continue
                A, Ab = amap(f, k), amap(k, f)
                p_, m_, arg = readout(A[None], g)
                b = Ab.argmax(-1)[arg[0]]
                qi = torch.arange(P, device=A.device)
                bwd = torch.hypot((b // g - qi // g).float(), (b % g - qi % g).float())
                p_, m_, bwd = p_[0].cpu().numpy()[idx], m_[0].cpu().numpy()[idx], bwd.cpu().numpy()[idx]
                pos[k] = p_; sc[k] = m_; val[k] = (bwd <= 1) & (m_ >= np.median(m_))
            out[f] = (pos, sc, val)
        return out

    @torch.no_grad()
    def __call__(self, x, keep_tokens=False):
        """x [S,3,518,518] in [0,1] -> dict of numpy outputs (camera points Xc from depth + K)."""
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        m = self.model
        xb = x[None]
        with torch.cuda.amp.autocast(dtype=self.dtype):
            tokens, ps = m.aggregator(xb)
        with torch.cuda.amp.autocast(enabled=False):
            pose_enc = m.camera_head(tokens)[-1]
            depth, dconf = m.depth_head(tokens, images=xb, patch_start_idx=ps)
            pts, _ = m.point_head(tokens, images=xb, patch_start_idx=ps)
        E, K = pose_encoding_to_extri_intri(pose_enc, (RES, RES))
        E, K = E[0].double().cpu().numpy(), K[0].double().cpu().numpy()
        D = depth[0, ..., 0].float().cpu().numpy()
        out = {"E": E, "K": K, "depth": D, "conf": dconf[0].float().cpu().numpy(),
               "points": pts[0].float().cpu().numpy(),
               "Xc": np.stack([G.unproject(D[s].astype(np.float64), K[s]) for s in range(len(D))])}
        if keep_tokens:
            out["_tokens"], out["_ps"] = tokens, ps
        return out

    @torch.no_grad()
    def track(self, tokens, ps, x, qframes, grids, iters=None):
        """Tracking head from the stored tokens. Returns {f: (pos [S,N,2], vis [S,N], conf [S,N])} in original order."""
        th = self.model.track_head
        with torch.cuda.amp.autocast(enabled=False):
            fmaps = th.feature_extractor([t.float() if t is not None else None for t in tokens], x[None], ps)
            out = {}
            S = x.shape[0]
            for f in qframes:
                perm = [f] + [k for k in range(S) if k != f]
                qp = torch.from_numpy(grids[f]).float().to(x.device)[None]
                coords, vis, conf = th.tracker(query_points=qp, fmaps=fmaps[:, perm], iters=iters or th.iters)
                inv = np.argsort(perm)
                out[f] = (coords[-1][0].float().cpu().numpy()[inv], vis[0].float().cpu().numpy()[inv],
                          conf[0].float().cpu().numpy()[inv])
        return out


class Pi3Model:
    name = "pi3"

    def __init__(self, device):
        if PI3_REPO not in sys.path:
            sys.path.insert(0, PI3_REPO)
        from pi3.models.pi3 import Pi3
        self.model = Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()
        self.weights = "yyfz233/Pi3"
        self.dtype = torch.bfloat16

    @torch.no_grad()
    def __call__(self, x, keep_tokens=False, valid=None):
        with torch.amp.autocast("cuda", dtype=self.dtype):
            pred = self.model(x[None])
        c2w = pred["camera_poses"][0].double().cpu().numpy()
        Xc = pred["local_points"][0].double().cpu().numpy()
        E = np.linalg.inv(c2w)[:, :3]
        K = np.stack([G.fit_intrinsics(Xc[s], None if valid is None else valid[s]) for s in range(len(Xc))])
        return {"E": E, "K": K, "depth": Xc[..., 2].astype(np.float32), "Xc": Xc,
                "conf": torch.sigmoid(pred["conf"][0, ..., 0]).float().cpu().numpy(),
                "points": pred["points"][0].float().cpu().numpy()}


class MAModel:
    """MapAnything / DA3 through MapAnything's wrappers (as run_models.py: same weights, resolution and normalisation;
    MapAnything = the released research checkpoint via model.infer). The 518 square input is resized to the model's
    resolution (DA3: 504) and the outputs back to 518 (bilinear). Cameras without quaternion conventions: c2w = rigid
    Kabsch fit of the world points to the camera points of the same view; K = fit_intrinsics on the camera points."""

    def __init__(self, name, device):
        from run_models import MODEL_CONFIG
        self.name, self.cfg = name, MODEL_CONFIG[name]
        if name == "mapanything":
            from mapanything.models import MapAnything
            self.model = MapAnything.from_pretrained("facebook/map-anything").to(device).eval()
            self.weights = "facebook/map-anything"
        else:
            from mapanything.models import init_model_from_config
            self.model = init_model_from_config(name, device=device).eval()
            self.weights = name

    def views(self, x):
        from run_models import DINO_MEAN, DINO_STD
        r = self.cfg["resolution"]
        t = F.interpolate(x, size=(r, r), mode="bilinear", align_corners=False, antialias=True) if r != RES else x
        if self.cfg["norm_type"] == "dinov2":
            t = (t - DINO_MEAN.to(t.device)) / DINO_STD.to(t.device)
        elif self.cfg["norm_type"] == "dust3r":
            t = (t - 0.5) / 0.5
        return [{"img": t[s:s + 1], "true_shape": np.array([[r, r]]), "idx": [s], "instance": [str(s)],
                 "data_norm_type": [self.cfg["norm_type"]]} for s in range(len(x))]

    @torch.no_grad()
    def __call__(self, x, keep_tokens=False, valid=None):
        v = self.views(x)
        if self.name == "mapanything":
            res = self.model.infer(v, memory_efficient_inference=False, use_amp=True, amp_dtype="bf16", apply_mask=False,
                                   mask_edges=False, apply_confidence_mask=False)
        else:
            res = self.model(v)

        def up(t):                                                            # [1,h,w,C] / [1,h,w] / [h,w] -> [518,518(,C)]
            t = t.float()
            while t.dim() > 3 and t.shape[0] == 1:
                t = t[0]
            if t.dim() == 3 and t.shape[0] == 1:
                t = t[0]
            t = t[None, None] if t.dim() == 2 else t.permute(2, 0, 1)[None]
            if t.shape[-1] != RES:
                t = F.interpolate(t, size=(RES, RES), mode="bilinear", align_corners=False)
            t = t[0].permute(1, 2, 0).cpu().numpy()
            return t[..., 0] if t.shape[-1] == 1 else t
        Xc = np.stack([up(r["pts3d_cam"]) for r in res]).astype(np.float64)
        Xw = np.stack([up(r["pts3d"]) for r in res]).astype(np.float64)
        conf = np.stack([up(r["conf"]) if r.get("conf") is not None else np.ones((RES, RES)) for r in res]).astype(np.float32)
        conf = conf.reshape(len(res), RES, RES)
        E, K = [], []
        for s in range(len(res)):
            m = (Xc[s, ..., 2] > 1e-6) & np.isfinite(Xw[s]).all(-1) & (np.ones((RES, RES), bool) if valid is None else valid[s])
            A, B = Xc[s][m][::7], Xw[s][m][::7]
            ma, mb = A.mean(0), B.mean(0)
            U, _, Vt = np.linalg.svd((B - mb).T @ (A - ma))
            Rc = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt     # c2w rotation
            tc = mb - Rc @ ma
            E.append(np.c_[Rc.T, -Rc.T @ tc]); K.append(G.fit_intrinsics(Xc[s], m))
        return {"E": np.stack(E), "K": np.stack(K), "depth": Xc[..., 2].astype(np.float32), "Xc": Xc, "conf": conf,
                "points": Xw.astype(np.float32)}


# ----------------------------------------------------------------------------- RAFT

class Raft:
    def __init__(self, device):
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        self.net = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()
        self.cache = {}

    def reset(self, im):
        self.im = F.pad(im * 2 - 1, (0, (-RES) % 8, 0, (-RES) % 8), mode="replicate")
        self.cache = {}

    @torch.no_grad()
    def raw(self, pairs, bs=8):
        todo = [p for p in pairs if p not in self.cache]
        for k in range(0, len(todo), bs):
            b = todo[k:k + bs]
            fl = self.net(self.im[[i for i, _ in b]], self.im[[j for _, j in b]])[-1][..., :RES, :RES]
            for (i, j), f in zip(b, fl):
                self.cache[(i, j)] = f

    def flow(self, i, j):
        """Forward flow i->j [H,W,2] and the refine_mc fb-consistency mask."""
        self.raw([(i, j), (j, i)])
        fw, bw = self.cache[(i, j)], self.cache[(j, i)]
        ys, xs = torch.meshgrid(torch.arange(RES, device=fw.device), torch.arange(RES, device=fw.device), indexing="ij")
        gx = (xs + fw[0]) / (RES - 1) * 2 - 1; gy = (ys + fw[1]) / (RES - 1) * 2 - 1
        bw_at = F.grid_sample(bw[None], torch.stack([gx, gy], -1)[None], align_corners=True)[0]
        err = (fw + bw_at).norm(dim=0)
        ok = (gx.abs() <= 1) & (gy.abs() <= 1) & (err < 1.0 + 0.05 * fw.norm(dim=0))
        return fw.permute(1, 2, 0).cpu().numpy(), ok.cpu().numpy()


def bilinear(img, xy):
    """img [H,W,C] or [H,W]; xy [N,2] -> [N,C] / [N] (border-clamped)."""
    H, W = img.shape[:2]
    x = np.clip(xy[:, 0], 0, W - 1.001); y = np.clip(xy[:, 1], 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ax, ay = x - x0, y - y0
    if img.ndim == 3:
        ax, ay = ax[:, None], ay[:, None]
    return ((1 - ax) * (1 - ay) * img[y0, x0] + ax * (1 - ay) * img[y0, x0 + 1] + (1 - ax) * ay * img[y0 + 1, x0]
            + ax * ay * img[y0 + 1, x0 + 1])


# ----------------------------------------------------------------------------- self-check

def partners(E, J):
    S = len(E)
    out = []
    for i in range(S):
        ang = [G.rot_angle(G.rel_pose(E[i], E[j])[:3, :3]) if j != i else np.inf for j in range(S)]
        out.append([int(j) for j in np.argsort(ang)[:min(J, S - 1)]])
    return out


def check_points(base, i, j, p, q, valid):
    """Self-check of matches p (frame i) -> q (frame j) against the model geometry. Returns |r|, dlog, r_perp, |s| [N]
    (NaN where invalid)."""
    Xc = bilinear(base["Xc"][i], p)
    ph, s, zj = G.implied_pos(Xc, base["E"][i], base["E"][j], base["K"][j])
    rn, dl, rp, sn = G.self_check(q, ph, s)
    bad = ~valid | (zj <= 1e-6) | (Xc[:, 2] <= 1e-6) | ~np.isfinite(rn)
    for a in (rn, dl, rp, sn):
        a[bad] = np.nan
    return rn, dl, rp, sn


def combine(per_partner):
    """[(rn, dl, rp, sn)] over partners -> px (median |r|), ld (|dlog| at max |s|), perp, s."""
    rn = np.stack([t[0] for t in per_partner]); dl = np.stack([t[1] for t in per_partner])
    rp = np.stack([t[2] for t in per_partner]); sn = np.stack([t[3] for t in per_partner])
    with np.errstate(all="ignore"):
        px = np.nanmedian(rn, 0)
        sb = np.where(np.isnan(sn), -1, sn)
        k = sb.argmax(0)
        idx = np.arange(rn.shape[1])
        ld, pp, ss = np.abs(dl[k, idx]), rp[k, idx], sn[k, idx]
    return px, ld, pp, ss


def internal_outputs(name, tr, base, grids, part, pairs, Q):
    """Self-check maps (patch-centre grid), pair features and BA tracks of an internal readout.
    tr: {query frame f: (pos [S,N,2] model-grid px, score [S,N], valid [S,N] bool)} with N = len(grids[f])."""
    S = len(grids)
    ng = max(len(g) for g in grids)
    keys = [f"{name}_px", f"{name}_ld", f"{name}_perp", f"{name}_s"]
    tk = {k: np.full((S, ng), np.nan, np.float32) for k in keys}
    gx = np.full((S, ng, 2), np.nan, np.float32)
    for i in range(S):
        g = grids[i]; pos, _, val = tr[i]
        gx[i, :len(g)] = g
        res_i = [check_points(base, i, j, g, pos[j].astype(np.float64), val[j]) for j in part[i]]
        for k, v in zip(keys, combine(res_i)):
            tk[k][i, :len(g)] = v
    out = dict(tk); out["grid_xy"] = gx
    pf = np.full((len(pairs), 4), np.nan)
    for n, (i, j) in enumerate(pairs):
        pos, _, val = tr[i]
        pf[n] = pair_feats(base, i, j, grids[i], pos[j].astype(np.float64), val[j])
    out[f"{name}_pair"] = pf
    out[f"{name}_tracks"] = np.concatenate([tr[q][0] for q in Q], 1).astype(np.float32)
    out[f"{name}_vis"] = np.concatenate([tr[q][2] for q in Q], 1)
    out[f"{name}_score"] = np.concatenate([tr[q][1] for q in Q], 1).astype(np.float16)
    out[f"{name}_qframe"] = np.concatenate([np.full(len(grids[q]), q, np.int16) for q in Q])
    out[f"{name}_qxy"] = np.concatenate([grids[q] for q in Q]).astype(np.float32)
    return out


def pair_feats(base, i, j, p, q, valid):
    F_ = G.fundamental(base["E"][i], base["E"][j], base["K"][i], base["K"][j])
    if valid.sum() < 8:
        return [np.nan, np.nan, np.nan, int(valid.sum())]
    sd = G.sampson(p[valid], q[valid], F_)
    rn, _, _, _ = check_points(base, i, j, p[valid], q[valid], np.ones(int(valid.sum()), bool))
    return [float(np.median(sd)), float(np.mean(sd > 2.0)), float(np.nanmedian(rn)), int(valid.sum())]


# ----------------------------------------------------------------------------- per item

def run_item(it, model, raft, device, a):
    t0 = time.time()
    im1024, x, coords, box = load_inputs(it["paths"], device)
    S = x.shape[0]
    cm = content_mask(box)
    out = {"id": it["id"], "S": S, "box": box, "coords": coords, "weights": model.weights}
    is_vggt = model.name == "vggt"
    base = model(x, keep_tokens=is_vggt) if is_vggt else model(x, valid=cm)
    att_qk = dict(model.att_store) if is_vggt and model.att_sel else None      # snapshot: later forwards overwrite the store
    dense = it.get("depth") is not None
    for k in ("E", "K"):
        out[k] = base[k]
    out["conf"] = base["conf"].astype(np.float16)
    out["depth"] = base["depth"].astype(np.float16)                         # BA initialisation needs it on every benchmark
    if dense:
        out["points"] = base["points"].astype(np.float16)
    pairs = G.pair_index(S)
    out["timing_model"] = time.time() - t0

    # ---- reorder dispersion (ReVar3R-style)
    t1 = time.time()
    rng = np.random.default_rng(zlib.crc32(it["id"].encode()))
    firsts = [0] + [int(f) for f in rng.choice(np.arange(1, S), min(N_PERM - 1, S - 1), replace=False)]
    perms = [list(range(S))]
    for f in firsts[1:]:
        rest = [k for k in range(S) if k != f]
        perms.append([f] + [int(v) for v in rng.permutation(rest)])
    logd, Es = [np.log(np.maximum(base["depth"], 1e-6))], [base["E"]]
    for perm in perms[1:]:
        o = model(x[perm]) if is_vggt else model(x[perm], valid=cm[perm])
        inv = np.argsort(perm)
        D = o["depth"][inv]
        Es.append(o["E"][inv])
        ld = np.log(np.maximum(D, 1e-6))
        for s in range(S):                                                  # one median scale per order and frame
            m = cm[s] & (base["depth"][s] > 0)
            ld[s] += np.median(logd[0][s][m]) - np.median(ld[s][m])
        logd.append(ld)
        del o
    L = np.stack(logd)
    out["perms"] = np.array(perms, np.int16)
    out["pair_var"] = np.array([np.mean([max(G.rot_angle(G.rel_pose(Ep[i], Ep[j])[:3, :3].T @ G.rel_pose(base["E"][i], base["E"][j])[:3, :3]),
                                              tdir_dev(G.rel_pose(Ep[i], Ep[j]), G.rel_pose(base["E"][i], base["E"][j])))
                                          for Ep in Es[1:]]) for i, j in pairs])
    out["Es_perm"] = np.stack(Es)
    if dense:
        out["u_var"] = L.std(0).astype(np.float16)
        out["ens_depth"] = np.exp(np.median(L, 0)).astype(np.float16)
    del L, logd
    out["timing_perm"] = time.time() - t1

    # ---- RAFT
    t2 = time.time()
    raft.reset(x)
    part = partners(base["E"], J_PARTNERS)
    out["partners"] = np.array(part, np.int16)
    Q = query_frames(S)
    out["qframes"] = np.array(Q, np.int16)
    grids = [grid_points(b) for b in box]
    need = {(i, j) for i in range(S) for j in part[i]} | {(q, k) for q in Q for k in range(S) if k != q}
    raft.raw(sorted(need | {(j, i) for i, j in need}))
    flows = {}

    def getf(i, j):
        if (i, j) not in flows:
            flows[(i, j)] = raft.flow(i, j)
        return flows[(i, j)]
    ys, xs = np.mgrid[0:RES, 0:RES]
    P_all = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float64)
    if dense:
        maps = {k: np.full((S, RES, RES), np.nan, np.float32) for k in ("raft_px", "raft_ld", "raft_perp", "raft_s")}
    for i in range(S):
        res_i = []
        for j in part[i]:
            fw, ok = getf(i, j)
            if dense:
                q = P_all + fw.reshape(-1, 2)
                res_i.append(check_points(base, i, j, P_all, q, (ok & cm[i]).ravel()))
        if dense:
            px, ld, pp, ss = combine(res_i)
            for k, v in zip(("raft_px", "raft_ld", "raft_perp", "raft_s"), (px, ld, pp, ss)):
                maps[k][i] = v.reshape(RES, RES)
    if dense:
        for k, v in maps.items():
            out[k] = v.astype(np.float16)
    # pair features + BA tracks from the Q query frames
    pf = np.full((len(pairs), 4), np.nan)
    trk, okk, qf, qxy = [], [], [], []
    for qi in Q:
        g = grids[qi]
        T = np.full((S, len(g), 2), np.nan, np.float32); V = np.zeros((S, len(g)), bool)
        T[qi] = g; V[qi] = True
        for k in range(S):
            if k == qi:
                continue
            fw, ok = getf(qi, k)
            T[k] = g + bilinear(fw, g)
            V[k] = ok[np.round(g[:, 1]).astype(int), np.round(g[:, 0]).astype(int)]
        trk.append(T); okk.append(V); qf.append(np.full(len(g), qi, np.int16)); qxy.append(g)
    for n, (i, j) in enumerate(pairs):
        src = (i, j) if i in Q else ((j, i) if j in Q else None)
        if src is None:
            continue
        a_, b_ = src
        g = grids[a_]
        fw, ok = getf(a_, b_)
        pf[n] = pair_feats(base, a_, b_, g, g + bilinear(fw, g), ok[np.round(g[:, 1]).astype(int), np.round(g[:, 0]).astype(int)])
    out["raft_pair"] = pf
    out["raft_tracks"] = np.concatenate(trk, 1).astype(np.float32); out["raft_vis"] = np.concatenate(okk, 1)
    out["raft_qframe"] = np.concatenate(qf); out["raft_qxy"] = np.concatenate(qxy).astype(np.float32)
    raft.cache = {}; del flows
    out["timing_raft"] = time.time() - t2

    # ---- internal readouts of the same forward pass (VGGT): tracking head, Pilot 2's attention correspondences
    if is_vggt:
        t3 = time.time()
        tr = model.track(base["_tokens"], base["_ps"], x, list(range(S)), grids)
        tr = {f: (v[0], v[1], v[1] > 0.2) for f, v in tr.items()}
        out.update(internal_outputs("trk", tr, base, grids, part, pairs, Q))
        out["timing_track"] = time.time() - t3
        del base["_tokens"]
        if model.att_sel:
            t5 = time.time()
            out.update(internal_outputs("att", model.attention_tracks(att_qk, S, grids), base, grids, part, pairs, Q))
            del att_qk
            out["timing_att"] = time.time() - t5

    # ---- official VGGSfM tracks (VGGT demo), 1024 px
    if is_vggt and a.vggsfm:
        del base
        torch.cuda.empty_cache()
        t4 = time.time()
        try:
            out.update(vggsfm_tracks(im1024, out["conf"].astype(np.float32), S))
        except Exception as e:
            out["vggsfm_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            print("  vggsfm FAIL", it["id"], out["vggsfm_error"], flush=True)
        out["timing_vggsfm"] = time.time() - t4
    out["timing_total"] = time.time() - t0
    return out


def tdir_dev(Ta, Tb):
    a, b = Ta[:3, 3], Tb[:3, 3]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 90.0
    return float(np.degrees(np.arccos(np.clip(abs(a @ b) / (na * nb), 0, 1))))


_DEMO = {}


@torch.no_grad()
def vggsfm_tracks(im1024, conf, S):
    from vggt_ba_baseline import setup_env, seed_all
    if "dc" not in _DEMO:
        _DEMO["dc"] = setup_env()
    from vggt.dependency.track_predict import predict_tracks
    seed_all(42)
    ys, xs = np.mgrid[0:RES, 0:RES]
    grid = np.stack([np.broadcast_to(xs, (S, RES, RES)), np.broadcast_to(ys, (S, RES, RES)),
                     np.broadcast_to(np.arange(S)[:, None, None], (S, RES, RES))], -1).astype(np.float32)
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        tracks, vis, confs, pts, _ = predict_tracks(im1024, conf=conf, points_3d=grid, masks=None, max_query_pts=4096,
                                                    query_frame_num=8, keypoint_extractor="aliked+sp", fine_tracking=True)
    torch.cuda.empty_cache()
    qf = pts[:, 2].round().astype(np.int16)
    qxy = tracks[qf, np.arange(tracks.shape[1])]
    return {"vgs_tracks": tracks.astype(np.float32), "vgs_vis": vis.astype(np.float16), "vgs_qframe": qf,
            "vgs_qxy1024": qxy.astype(np.float32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True, choices=["vggt", "pi3", "mapanything", "da3"])
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--vggsfm", action="store_true"); ap.add_argument("--only", default="")
    ap.add_argument("--att_heads", default=ATT_HEADS, help='Pilot 2 attention heads "L:h,..." ("" = off)')
    a = ap.parse_args()
    items = [it for f in a.items for it in json.load(open(f))]
    if a.only:
        items = [it for it in items if a.only in it["id"]]
    k_, n_ = map(int, a.shard.split("/"))
    items = items[k_::n_]
    if a.limit:
        items = items[:a.limit]
    device = "cuda"
    model = VGGTModel(device, a.att_heads) if a.model == "vggt" else Pi3Model(device) if a.model == "pi3" else \
        MAModel(a.model, device)
    raft = Raft(device)
    od = os.path.join(a.out, a.model); os.makedirs(od, exist_ok=True)
    print(f"[p2b_infer] gpu={torch.cuda.get_device_name(0)} model={a.model} items={len(items)} vggsfm={a.vggsfm}", flush=True)
    t0 = time.time(); nf = 0
    for n, it in enumerate(items):
        of = os.path.join(od, it["id"] + ".npz")
        if os.path.exists(of):
            continue
        try:
            o = run_item(it, model, raft, device, a)
            np.savez_compressed(of + ".tmp.npz", **o)
            os.replace(of + ".tmp.npz", of)
        except Exception:
            nf += 1
            print("FAIL", it["id"], traceback.format_exc()[-1500:], flush=True)
            torch.cuda.empty_cache()
            continue
        if n % 10 == 0:
            tm = {k[7:]: round(float(v), 1) for k, v in o.items() if k.startswith("timing_")}
            print(f"  {n}/{len(items)} {it['id']} S={o['S']} {tm} avg {(time.time() - t0) / (n + 1):.1f}s "
                  f"mem={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
    print(f"[p2b_infer] done fails={nf} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
