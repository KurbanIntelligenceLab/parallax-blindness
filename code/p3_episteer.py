"""P3 EpiSteer: training-free epipolar attention steering for feed-forward 3D models (VGGT, pi3).

Idea (ops/pivot/I_ideas.md, Idea 1). Given cameras {K, R, t} for the S input views (known, or the model's own first
pass), add the logit bias b = -d^2 / (2 sigma^2) to every cross-view patch-to-patch entry of the global-attention
blocks >= l0, where d is the key patch's distance (in patches) to the query's epipolar segment in the key's view.
Same-view entries and special tokens (VGGT camera + registers, pi3 registers) are untouched. One parameter sigma.

Epipolar segment: the query ray X(z) = C_i + z * R_i^T K_i^-1 x for camera-i depth z in [zmin, zmax], clipped to the
part in front of camera j, projected into view j (a 2D segment; a point under pure rotation). Default range: the
whole ray (zmin, zmax relative to the cameras' baseline scale); optional per-query range [D / r, D * r] from a depth
map D (pass 1). Distances are computed between patch centres of the model image.

Attention is replaced by a re-implementation of each block's own forward (same qkv / qk-norm / RoPE code) that adds
the bias as a float attn_mask in F.scaled_dot_product_attention. With the steerer inactive, the original forward runs
(bit-identical). Both models put S frames x (5 special + P patch) tokens frame-major into one global sequence.

Global-layer index: VGGT aggregator.global_blocks[l] (l = 0..23); pi3 decoder[2l + 1] (l = 0..17; even decoder
blocks are frame attention).

Capture (analysis): for every hooked layer, the softmax of the patch queries over all tokens is formed from the
same q, k (chunked), and the cross-view patch mass within k patches of the epipolar segment (and of the GT match, if
given) is accumulated per head.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

PATCH = 14
N_SPECIAL = 5           # VGGT: camera + 4 registers; pi3: 5 registers


# ----------------------------------------------------------------------------- geometry

def patch_centres(gh, gw, off, device):
    """[P, 2] (x, y) model-pixel centres of a gh x gw patch grid; off = 6.5 (integer pixel-centre convention) or
    7.0 (continuous convention, pixel i spans [i, i+1])."""
    ii, jj = torch.meshgrid(torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij")
    return torch.stack([jj.reshape(-1) * PATCH + off, ii.reshape(-1) * PATCH + off], 1).double()


def seg_dist(K, w2c, gh, gw, off=6.5, zrange=None, zrel=(1e-2, 1e3), cap=64.0):
    """Epipolar-segment distances d[i, p, j, q] (patches, float32, capped) from query patch p of view i to key patch q
    of view j. K [S,3,3], w2c [S,3|4,4] (OpenCV), torch float64 on the target device.
    zrange: None (whole ray: z in [zrel[0], zrel[1]] x scene scale, scene scale = median camera-centre distance to the
    mean centre, or 1 if all centres coincide) or a pair of [S, P] tensors (per-query zmin, zmax in camera-i depth).
    d[i, :, i, :] = 0 (never used: same-view entries are not biased)."""
    S = K.shape[0]
    dev = K.device
    P = gh * gw
    R, t = w2c[:, :3, :3], w2c[:, :3, 3]
    C = -(R.transpose(1, 2) @ t[..., None])[..., 0]                                     # [S, 3] centres
    if zrange is None:
        sc = (C - C.mean(0)).norm(dim=1).median().item()
        sc = sc if sc > 1e-9 else 1.0
        zmin = torch.full((S, P), zrel[0] * sc, dtype=torch.float64, device=dev)
        zmax = torch.full((S, P), zrel[1] * sc, dtype=torch.float64, device=dev)
    else:
        zmin, zmax = zrange[0].double(), zrange[1].double()
    xy = patch_centres(gh, gw, off, dev)                                                # [P, 2]
    xh = torch.cat([xy, torch.ones(P, 1, dtype=torch.float64, device=dev)], 1)          # [P, 3]
    out = torch.zeros(S, P, S, P, dtype=torch.float32, device=dev)
    eps = 1e-6
    for i in range(S):
        ray_c = xh @ torch.linalg.inv(K[i]).T                                           # [P, 3], z = 1 (camera i)
        ray_w = ray_c @ R[i]                                                            # R_i^T ray  (row form)
        for j in range(S):
            if j == i:
                continue
            a = (R[j] @ C[i] + t[j])[None].expand(P, 3)                                 # camera-j coords of C_i
            b = ray_w @ R[j].T                                                          # direction in camera j
            lo, hi = zmin[i].clone(), zmax[i].clone()
            az, bz = a[:, 2], b[:, 2]
            # keep the part with a_z + z b_z > eps
            pos = bz > 1e-12
            neg = bz < -1e-12
            zc = (eps - az) / torch.where(pos | neg, bz, torch.ones_like(bz))
            lo = torch.where(pos, torch.maximum(lo, zc), lo)
            hi = torch.where(neg, torch.minimum(hi, zc), hi)
            empty = (lo >= hi) | (~pos & ~neg & (az <= eps))
            lo = torch.where(empty, zmin[i], lo); hi = torch.where(empty, zmin[i] + 1, hi)
            p0 = (a + lo[:, None] * b) @ K[j].T
            p1 = (a + hi[:, None] * b) @ K[j].T
            p0 = p0[:, :2] / p0[:, 2:].clamp_min(eps); p1 = p1[:, :2] / p1[:, 2:].clamp_min(eps)
            # clip the 2D segment to the image grown by `cap` patches (Liang-Barsky, float64, direction kept): any part
            # outside is farther than cap from every key centre, so distances below cap are unchanged
            p0, p1, miss = clip_segment(p0, p1, -cap * PATCH, -cap * PATCH, (gw + cap) * PATCH, (gh + cap) * PATCH)
            empty = empty | miss
            # point-to-segment distance of every key centre
            p0 = p0.float(); p1 = p1.float(); y = xy.float()
            v = p1 - p0                                                                 # [P, 2]
            w = y[None, :, :] - p0[:, None, :]                                          # [P, Q, 2]
            L2 = (v * v).sum(-1).clamp_min(1e-12)
            u = ((w * v[:, None, :]).sum(-1) / L2[:, None]).clamp(0, 1)
            d = (w - u[..., None] * v[:, None, :]).norm(dim=-1) / PATCH
            d[empty] = cap
            out[i, :, j, :] = d.clamp_max(cap)
    return out


def clip_segment(p0, p1, x0, y0, x1, y1):
    """Liang-Barsky clipping of segments p0 -> p1 ([P, 2]) to the box; returns clipped p0, p1 and a miss mask."""
    d = p1 - p0
    t0 = torch.zeros(len(p0), dtype=p0.dtype, device=p0.device); t1 = torch.ones_like(t0)
    miss = torch.zeros(len(p0), dtype=torch.bool, device=p0.device)
    for pk, qk in ((-d[:, 0], p0[:, 0] - x0), (d[:, 0], x1 - p0[:, 0]), (-d[:, 1], p0[:, 1] - y0), (d[:, 1], y1 - p0[:, 1])):
        par = pk.abs() < 1e-12
        miss |= par & (qk < 0)
        r = qk / torch.where(par, torch.ones_like(pk), pk)
        t0 = torch.where(~par & (pk < 0), torch.maximum(t0, r), t0)
        t1 = torch.where(~par & (pk > 0), torch.minimum(t1, r), t1)
    miss |= t0 > t1
    return p0 + t0[:, None] * d, p0 + t1[:, None] * d, miss


def match_dist(K, w2c, depth_p, gh, gw, off=6.5, cap=64.0):
    """Distance (patches) from key patch q of view j to the GT match of query patch p of view i, from per-patch GT
    depth depth_p [S, P] (nan = invalid). Returns d [S,P,S,P] (cap where invalid / behind / outside)."""
    S = K.shape[0]; dev = K.device; P = gh * gw
    R, t = w2c[:, :3, :3], w2c[:, :3, 3]
    xy = patch_centres(gh, gw, off, dev)
    xh = torch.cat([xy, torch.ones(P, 1, dtype=torch.float64, device=dev)], 1)
    out = torch.full((S, P, S, P), cap, dtype=torch.float32, device=dev)
    W, H = gw * PATCH, gh * PATCH
    for i in range(S):
        Xc = (xh @ torch.linalg.inv(K[i]).T) * depth_p[i][:, None]
        Xw = (Xc - t[i]) @ R[i]                                                         # R^T (Xc - t)
        for j in range(S):
            if j == i:
                continue
            Xj = Xw @ R[j].T + t[j]
            pj = Xj @ K[j].T
            ok = torch.isfinite(depth_p[i]) & (Xj[:, 2] > 1e-6)
            pj = pj[:, :2] / Xj[:, 2:].clamp_min(1e-6)
            ok &= (pj[:, 0] >= 0) & (pj[:, 0] < W) & (pj[:, 1] >= 0) & (pj[:, 1] < H)
            d = (pj[:, None, :] - xy[None]).norm(dim=-1).float() / PATCH
            d[~ok] = cap
            out[i, :, j, :] = d.clamp_max(cap)
    return out


def patch_depth(depth, gh, gw, valid_min=1e-4):
    """[S, H, W] depth -> [S, P] median of valid pixels per 14x14 patch (nan if none)."""
    S, H, W = depth.shape
    d = torch.as_tensor(depth, dtype=torch.float64)[:, :gh * PATCH, :gw * PATCH]
    d = d.reshape(S, gh, PATCH, gw, PATCH).permute(0, 1, 3, 2, 4).reshape(S, gh * gw, PATCH * PATCH)
    d = torch.where(torch.isfinite(d) & (d > valid_min), d, torch.full_like(d, float("nan")))
    return torch.nanmedian(d, dim=-1).values


# ----------------------------------------------------------------------------- bias

def build_bias(dist, sigma, dtype, n_special=N_SPECIAL, floor=-1e4):
    """dist [S,P,S,P] -> attn_mask [1, 1, N, N] (N = S (n_special + P)), a view of a buffer whose last dim is padded to
    a multiple of 16 (memory-efficient kernel alignment). Cross-view patch-patch entries: -d^2 / (2 sigma^2)."""
    S, P = dist.shape[0], dist.shape[1]
    T = n_special + P
    N = S * T
    Np = (N + 15) // 16 * 16
    buf = torch.zeros(N, Np, dtype=dtype, device=dist.device)
    m = buf[:, :N].view(S, T, S, T)
    b = (-(dist.float() ** 2) / (2.0 * sigma * sigma)).clamp_min(floor)
    for i in range(S):
        b[i, :, i, :] = 0.0
    m[:, n_special:, :, n_special:] = b.to(dtype)
    return buf[:, :N][None, None]


# ----------------------------------------------------------------------------- steering hooks

class Steerer:
    """Replaces the global-attention forward of the given layers. State: bias (attn_mask or None), active layers
    (>= l0), capture (dict of distance tensors for the on-line-mass analysis or None)."""

    def __init__(self, model_name, model, layers=None):
        self.name = model_name
        if model_name == "vggt":
            self.attns = [blk.attn for blk in model.aggregator.global_blocks]
        elif model_name == "pi3":
            self.attns = [model.decoder[2 * l + 1].attn for l in range(len(model.decoder) // 2)]
        else:
            raise ValueError(model_name)
        self.n_layers = len(self.attns)
        self.layers = list(range(self.n_layers)) if layers is None else list(layers)
        self.bias = None            # [1,1,N,N] or None
        self.l0 = self.n_layers     # steer layers >= l0 (n_layers = none)
        self.l1 = self.n_layers     # ... and < l1
        self.realloc = False        # True: reallocation variant (per-view mass kept)
        self.heads = None           # {layer: [heads]} to steer only those heads
        self.alpha = 1.0
        self.T = None               # tokens per frame (realloc)
        self.active = False         # False: original forwards
        self.capture = None         # {"S", "P", "epi": dist, "match": dist or None, "bands": (1,2,4)}
        self.stats = {}
        self._orig = {}
        for l in self.layers:
            a = self.attns[l]
            self._orig[l] = a.forward
            a.forward = self._make(l, a)

    def remove(self):
        for l, f in self._orig.items():
            self.attns[l].forward = f

    def set(self, bias=None, l0=None, l1=None, realloc=False, P=None, heads=None, alpha=1.0):
        self.bias = bias
        self.alpha = alpha          # blend: o + alpha (o_steered - o)
        self.heads = heads          # {layer: [head indices]} or None (all heads)
        self.realloc = realloc
        self.T = None if P is None else N_SPECIAL + P
        self.l0 = self.n_layers if l0 is None else l0
        self.l1 = self.n_layers if l1 is None else l1
        self.active = bias is not None or self.capture is not None

    def _qkv(self, a, x, pos):
        B, N, C = x.shape
        if self.name == "vggt":
            qkv = a.qkv(x).reshape(B, N, 3, a.num_heads, a.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = a.q_norm(q), a.k_norm(k)
        else:
            qkv = a.qkv(x).reshape(B, N, 3, a.num_heads, C // a.num_heads).transpose(1, 3)
            q, k, v = [qkv[:, :, i] for i in range(3)]
            q, k = a.q_norm(q).to(v.dtype), a.k_norm(k).to(v.dtype)
        if a.rope is not None:
            q = a.rope(q, pos); k = a.rope(k, pos)
        return q, k, v

    def _make(self, l, a):
        st = self
        orig = a.forward

        if self.name == "vggt":
            def fwd(x, pos=None):
                if not st.active:
                    return orig(x, pos=pos)
                return st._steered(l, a, x, pos)
        else:
            def fwd(x, attn_bias=None, xpos=None):
                if not st.active:
                    return orig(x, attn_bias=attn_bias, xpos=xpos)
                return st._steered(l, a, x, xpos)
        return fwd

    def _steered(self, l, a, x, pos):
        B, N, C = x.shape
        q, k, v = self._qkv(a, x, pos)
        mask = self.bias if (self.bias is not None and self.l0 <= l < self.l1) else None
        if self.capture is not None:
            self._observe(l, q, k, mask)
        sel = None if (mask is None or self.heads is None) else self.heads.get(l)
        if mask is not None and sel is not None and len(sel) == 0:
            mask = None                                   # no selected head in this layer
        if mask is not None and (sel is not None or self.alpha != 1.0):
            o = self._plain(q, k, v)
            sel = list(range(q.shape[1])) if sel is None else sel
            qs, ks, vs = q[:, sel], k[:, sel], v[:, sel]
            if self.realloc:
                os_ = self._realloc(qs, ks, vs, mask)
            else:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    os_ = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask.to(q.dtype))
            o0 = o[:, sel].float()
            o[:, sel] = (o0 + self.alpha * (os_.float() - o0)).to(o.dtype)   # alpha = 1: steered heads replaced
        elif mask is None:
            o = self._plain(q, k, v)
        elif self.realloc:
            o = self._realloc(q, k, v, mask)
        else:
            assert B == 1 and mask.shape[-1] == N, (B, mask.shape, N)
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype))
        o = o.transpose(1, 2).reshape(B, N, C)
        return a.proj_drop(a.proj(o))

    def _plain(self, q, k, v):
        """The block's own SDPA call (same backend choice as the original forward)."""
        if self.name == "pi3" and q.dtype == torch.bfloat16:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v)
        if self.name == "pi3":
            with sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v)
        return F.scaled_dot_product_attention(q, k, v)

    def _realloc(self, q, k, v, mask, max_bytes=2 ** 31):
        """Reallocation variant: keep each query's attention mass on every view (and on special tokens) as the
        original softmax gives it; within the patch tokens of each view, redistribute it by softmax(logit + bias).
        Same-view entries have zero bias, so they are unchanged. Explicit attention in fp32, chunked over heads."""
        _, H, N, d = q.shape
        S = N // self.T
        out = torch.empty_like(q)
        hc = max(1, int(max_bytes // (N * N * 4 * 3)))
        bias = mask[0, 0].float().view(N, S, self.T)[..., N_SPECIAL:]               # [N, S, P]
        for h0 in range(0, H, hc):
            h1 = min(H, h0 + hc)
            L = torch.einsum("hqd,hkd->hqk", q[0, h0:h1].float(), k[0, h0:h1].float()) * d ** -0.5
            A = torch.softmax(L, -1).view(h1 - h0, N, S, self.T)
            m0 = A[..., N_SPECIAL:].sum(-1, keepdim=True)                            # mass per (query, view)
            Bv = torch.softmax(L.view(h1 - h0, N, S, self.T)[..., N_SPECIAL:] + bias[None], -1)
            A[..., N_SPECIAL:] = m0 * Bv
            del L, Bv
            out[0, h0:h1] = torch.einsum("hqk,hkd->hqd", A.view(h1 - h0, N, N), v[0, h0:h1].float()).to(q.dtype)
            del A
        return out

    @torch.no_grad()
    def _observe(self, l, q, k, mask, chunk=512):
        """Accumulate per-head cross-view mass stats of the patch queries of every view."""
        cap = self.capture
        S, P = cap["S"], cap["P"]
        T = N_SPECIAL + P
        q, k = q[0].float(), k[0].float()                         # [H, N, d]
        H, N, dd = q.shape
        scale = dd ** -0.5
        bands = cap["bands"]
        nb = len(bands)
        acc = self.stats.setdefault(l, {kk: torch.zeros(H, dtype=torch.float64, device=q.device) for kk in
                                        ["n", "cross"] + [f"epi{b}" for b in bands] + [f"epi_frac{b}" for b in bands]
                                        + [f"chance{b}" for b in bands] + ["n_m", "cross_m"] + [f"match{b}" for b in bands]
                                        + [f"match_frac{b}" for b in bands] + [f"mchance{b}" for b in bands]})
        patch_idx = torch.cat([torch.arange(s * T + N_SPECIAL, (s + 1) * T, device=q.device) for s in range(S)])
        for i in range(S):
            for c0 in range(0, P, chunk):
                c1 = min(P, c0 + chunk)
                rows = i * T + N_SPECIAL + torch.arange(c0, c1, device=q.device)
                lg = torch.einsum("hqd,hnd->hqn", q[:, rows], k) * scale
                if mask is not None:
                    lg = lg + mask[0, 0, rows].float()[None]
                A = torch.softmax(lg, -1)[:, :, patch_idx].view(H, c1 - c0, S, P)       # [H, c, S, P]
                other = [j for j in range(S) if j != i]
                Ao = A[:, :, other]                                                       # [H, c, S-1, P]
                cross = Ao.sum((2, 3))                                                    # [H, c]
                de = cap["epi"][i, c0:c1][:, other]                                       # [c, S-1, P]
                acc["n"] += c1 - c0
                acc["cross"] += cross.sum(1).double()
                for b in bands:
                    inb = (de < b).float()
                    mb = (Ao * inb[None]).sum((2, 3))
                    acc[f"epi{b}"] += mb.sum(1).double()
                    acc[f"epi_frac{b}"] += (mb / cross.clamp_min(1e-12)).sum(1).double()
                    acc[f"chance{b}"] += inb.mean((1, 2)).sum().double()
                if cap.get("match") is not None:
                    dm = cap["match"][i, c0:c1][:, other]                                 # [c, S-1, P]
                    vis = (dm.min(-1).values < cap["cap"] - 1e-3)                         # [c, S-1] match exists
                    if vis.any():
                        vm = vis.float()[None, :, :, None]
                        cross_v = (Ao * vm).sum((2, 3))                                   # mass in views where it is visible
                        nv = vis.any(1)                                                   # queries with >= 1 visible view
                        acc["n_m"] += nv.sum().double()
                        acc["cross_m"] += cross_v[:, nv].sum(1).double()
                        for b in bands:
                            inb = (dm < b).float() * vm[0]
                            mb = (Ao * inb[None]).sum((2, 3))
                            acc[f"match{b}"] += mb[:, nv].sum(1).double()
                            acc[f"match_frac{b}"] += (mb[:, nv] / cross_v[:, nv].clamp_min(1e-12)).sum(1).double()
                            acc[f"mchance{b}"] += (inb.sum((1, 2)) / (vis.float().sum(1) * P).clamp_min(1))[nv].sum().double()


# ----------------------------------------------------------------------------- camera helpers

def intrinsics_from_local_points(lp, conf=None):
    """pi3 local points [S, H, W, 3] -> K [S, 3, 3] (integer pixel-centre convention), LS fit of
    u = fx X/Z + cx, v = fy Y/Z + cy over all pixels (Z > 0)."""
    S, H, W, _ = lp.shape
    lp = lp.double()
    vv, uu = torch.meshgrid(torch.arange(H, dtype=torch.float64, device=lp.device),
                            torch.arange(W, dtype=torch.float64, device=lp.device), indexing="ij")
    Ks = []
    for s in range(S):
        Z = lp[s, ..., 2]
        ok = Z > 1e-6
        x = (lp[s, ..., 0] / Z.clamp_min(1e-6))[ok]; y = (lp[s, ..., 1] / Z.clamp_min(1e-6))[ok]
        A = torch.stack([x, torch.ones_like(x)], 1)
        fx, cx = torch.linalg.lstsq(A, uu[ok][:, None]).solution[:, 0]
        A = torch.stack([y, torch.ones_like(y)], 1)
        fy, cy = torch.linalg.lstsq(A, vv[ok][:, None]).solution[:, 0]
        Ks.append(torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float64, device=lp.device))
    return torch.stack(Ks)


def umeyama_scale(C_src, C_dst):
    """Scale of the Sim(3) aligning camera centres C_src -> C_dst ([S, 3] numpy)."""
    X, Y = C_src - C_src.mean(0), C_dst - C_dst.mean(0)
    vx = (X ** 2).sum() / len(X)
    if vx < 1e-12:
        return 1.0
    U, D, Vt = np.linalg.svd(Y.T @ X / len(X))
    Sg = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        Sg[2, 2] = -1
    return float(np.trace(np.diag(D) @ Sg) / vx)


def centres(w2c):
    w2c = np.asarray(w2c, np.float64)
    return -np.einsum("sji,sj->si", w2c[:, :3, :3], w2c[:, :3, 3])
