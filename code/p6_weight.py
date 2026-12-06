"""P6: training-free soft down-weighting of degraded frames inside the global attention of feed-forward 3D models.

Every global-attention layer of VGGT (aggregator.global_blocks[l], l = 0..23), pi3 (decoder[2l+1], l = 0..17) and DA3
(backbone blocks i >= alt_start with i odd) attends over all S frames x T tokens (frame-major; T = special tokens +
patches). Given a per-frame degradation d_j >= 0 (normalised score, see norm_score), the logits of every query of frame
i onto every key token of frame j != i get the bias b_j = -alpha * d_j. Same-view entries are untouched, so a degraded
frame still sees its own content and the clean frames, while the clean frames listen less to it. One parameter alpha
(plus the layer range). Two variants:
  plain  the bias enters the softmax: the mass taken from frame j flows to every other key (own view included).
  xre    cross-view reallocation: each query keeps its own-view mass and its total cross-view mass exactly as the
         original softmax gives them; only the split of the cross-view mass among the other frames changes,
         M'_ij = C_i M_ij exp(b_j), C_i = sum_j' M_ij' / sum_j' M_ij' exp(b_j'). The token distribution inside each
         view is unchanged. (P3's per-patch reallocation keeps per-view mass, so a per-frame bias would cancel in it.)
alpha -> infinity: the clean frames ignore frame j entirely, but frame j is still registered against them (a soft
"one-way" rejection that needs no rerun).

Capture (base pass, for the Step-1 signal): per global layer, the head-mean attention mass that the patch queries of
frame i put on all tokens of frame j (M [L, S, S], every `qstep`-th query patch), the mean entropy of each frame's
cross-view attention, and the mean norm of each frame's patch tokens and special tokens at the block output.
The hooked forward re-implements each block's own attention (qkv, qk-norm, RoPE) as P3's Steerer does; with the
weighter inactive the original forward runs.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def find_da3_vit(model):
    for m in model.modules():
        if hasattr(m, "alt_start") and hasattr(m, "blocks") and getattr(m, "alt_start", -1) != -1:
            return m
    raise RuntimeError("DA3 backbone with alt_start not found")


class Weighter:
    def __init__(self, name, model):
        self.name = name
        if name == "vggt":
            self.blocks = list(model.aggregator.global_blocks)
        elif name == "pi3":
            self.blocks = [model.decoder[2 * l + 1] for l in range(len(model.decoder) // 2)]
        elif name == "da3":
            vit = find_da3_vit(model)
            self.blocks = [b for i, b in enumerate(vit.blocks) if i >= vit.alt_start and i % 2 == 1]
        else:
            raise ValueError(name)
        self.attns = [b.attn for b in self.blocks]
        self.n_layers = len(self.attns)
        self.S = self.P = None
        self.bias = None            # [S] per-key-frame logit bias (<= 0) or None
        self.mode = "plain"
        self.layers = set()
        self.capture = False
        self.qstep = 3
        self.stats = {}
        self._orig, self._hooks = {}, []
        for l, a in enumerate(self.attns):
            self._orig[l] = a.forward
            a.forward = self._make(l, a)
            self._hooks.append(self.blocks[l].register_forward_hook(self._block_out(l)))

    def remove(self):
        for l, f in self._orig.items():
            self.attns[l].forward = f
        for h in self._hooks:
            h.remove()

    def set(self, S, P, bias=None, layers=None, mode="plain", capture=False, patch_only=False):
        self.S, self.P = S, P
        self.patch_only = patch_only
        self.bias = None if bias is None else torch.as_tensor(bias, dtype=torch.float32)
        self.layers = set(range(self.n_layers)) if layers is None else set(layers)
        self.mode = mode
        self.capture = capture
        if capture:
            self.stats = {}

    @property
    def active(self):
        return self.capture or (self.bias is not None and float(self.bias.abs().max()) > 0)

    # ------------------------------------------------------------------ attention
    def _qkv(self, a, x, pos):
        B, N, C = x.shape
        H = a.num_heads
        if self.name == "pi3":
            qkv = a.qkv(x).reshape(B, N, 3, H, C // H).transpose(1, 3)
            q, k, v = [qkv[:, :, i] for i in range(3)]
            q, k = a.q_norm(q).to(v.dtype), a.k_norm(k).to(v.dtype)
        else:
            qkv = a.qkv(x).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = a.q_norm(q), a.k_norm(k)
        if a.rope is not None and pos is not None:
            q = a.rope(q, pos); k = a.rope(k, pos)
        return q, k, v

    def _make(self, l, a):
        st, orig = self, a.forward
        if self.name == "pi3":
            def fwd(x, attn_bias=None, xpos=None):
                if not st.active:
                    return orig(x, attn_bias=attn_bias, xpos=xpos)
                return st._fwd(l, a, x, xpos)
        elif self.name == "da3":
            def fwd(x, pos=None, attn_mask=None):
                if not st.active or attn_mask is not None:
                    return orig(x, pos=pos, attn_mask=attn_mask)
                return st._fwd(l, a, x, pos)
        else:
            def fwd(x, pos=None):
                if not st.active:
                    return orig(x, pos=pos)
                return st._fwd(l, a, x, pos)
        return fwd

    def _fwd(self, l, a, x, pos):
        B, N, C = x.shape
        assert B == 1 and N % self.S == 0, (B, N, self.S)
        q, k, v = self._qkv(a, x, pos)
        if self.capture:
            self._observe(l, q, k)
        if self.bias is not None and l in self.layers and float(self.bias.abs().max()) > 0:
            o = self._weighted(q, k, v)
        else:
            o = self._plain(q, k, v)
        o = o.transpose(1, 2).reshape(B, N, C)
        return a.proj_drop(a.proj(o))

    def _plain(self, q, k, v):
        """The block's own SDPA call (same backend choice as the original forward; P3 Steerer._plain)."""
        if self.name == "pi3" and q.dtype == torch.bfloat16:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return F.scaled_dot_product_attention(q, k, v)
        if self.name == "pi3":
            with sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v)
        return F.scaled_dot_product_attention(q, k, v)

    def _weighted(self, q, k, v):
        S = self.S
        _, H, N, d = q.shape
        T = N // S
        b = self.bias.to(q.device)
        out = torch.empty_like(q)
        for i in range(S):
            qi = q[:, :, i * T:(i + 1) * T]
            bi = b.clone(); bi[i] = 0.0
            if self.mode == "plain":
                Np = (N + 15) // 16 * 16                                # last-dim alignment of the efficient kernel
                buf = torch.zeros(T, Np, dtype=q.dtype, device=q.device)
                row = bi.repeat_interleave(T).view(S, T)
                if getattr(self, "patch_only", False):
                    row[:, :T - self.P] = 0.0                            # special tokens of every frame unbiased
                buf[:, :N] = row.reshape(-1).to(q.dtype)[None]
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    out[:, :, i * T:(i + 1) * T] = F.scaled_dot_product_attention(qi, k, v, attn_mask=buf[:, :N][None, None])
            else:                                                       # xre, explicit fp32 attention
                assert not getattr(self, "patch_only", False), "pk is implemented for plain only"
                L = torch.einsum("bhqd,bhkd->bhqk", qi.float(), k.float()) * d ** -0.5
                A = torch.softmax(L, -1).view(1, H, T, S, T)
                del L
                M = A.sum(-1)                                           # [1,H,T,S] mass per key frame
                w = torch.exp(bi.to(A.device))                          # [S]
                cross = M.sum(-1) - M[..., i]
                wcross = (M * w).sum(-1) - M[..., i] * w[i]
                f = w[None, None, None, :] * (cross / wcross.clamp_min(1e-20))[..., None]
                f[..., i] = 1.0
                A = A * f[..., None]
                out[:, :, i * T:(i + 1) * T] = torch.einsum("bhqk,bhkd->bhqd", A.view(1, H, T, N), v.float()).to(q.dtype)
                del A
        return out

    # ------------------------------------------------------------------ capture
    @torch.no_grad()
    def _observe(self, l, q, k):
        S = self.S
        _, H, N, d = q.shape
        T = N // S
        P = self.P
        sp = T - P
        M = torch.zeros(S, S, dtype=torch.float64)
        ent = torch.zeros(S, dtype=torch.float64)
        kf = k[0].float()
        for i in range(S):
            qi = q[0, :, i * T + sp:(i + 1) * T:self.qstep].float()               # [H, Q, d] patch queries
            A = torch.softmax(qi @ kf.transpose(1, 2) * d ** -0.5, -1)          # [H, Q, N]
            Mi = A.view(H, -1, S, T).sum(-1)                                      # [H, Q, S]
            M[i] = Mi.mean((0, 1)).double().cpu()
            mask = torch.ones(S, dtype=torch.bool, device=A.device); mask[i] = False
            Ac = A.view(H, -1, S, T)[:, :, mask].reshape(H, A.shape[1], -1)
            Ac = Ac / Ac.sum(-1, keepdim=True).clamp_min(1e-20)
            ent[i] = float(-(Ac * Ac.clamp_min(1e-20).log()).sum(-1).mean())
            del A, Ac
        self.stats.setdefault("M", {})[l] = M.numpy()
        self.stats.setdefault("ent", {})[l] = ent.numpy()

    def _block_out(self, l):
        st = self

        def hook(mod, inp, out):
            if not st.capture:
                return
            x = out[0] if isinstance(out, tuple) else out
            x = x.reshape(-1, x.shape[-1]) if x.dim() == 3 else x.reshape(-1, x.shape[-1])
            S = st.S
            T = x.shape[0] // S
            sp = T - st.P
            xn = x.float().view(S, T, -1).norm(dim=-1)
            st.stats.setdefault("pnorm", {})[l] = xn[:, sp:].mean(1).cpu().numpy()
            st.stats.setdefault("snorm", {})[l] = xn[:, :sp].mean(1).cpu().numpy() if sp > 0 else np.zeros(S)
        return hook


# ----------------------------------------------------------------------------- scores

def norm_score(u, floor=None, cap=4.0):
    """Badness u [S] (higher = worse) -> d [S] >= 0: robust z-score above the set median,
    d = clip((u - med) / max(1.4826 MAD, floor), 0, cap) / cap  (in [0, 1]).
    floor defaults to 0.25 x |median| + 1e-6 so that a set of equally good frames does not blow up tiny differences."""
    u = np.asarray(u, np.float64)
    med = np.median(u)
    s = 1.4826 * np.median(np.abs(u - med))
    fl = (0.25 * abs(med) + 1e-6) if floor is None else floor
    return np.clip((u - med) / max(s, fl), 0, cap) / cap


def lap_badness(x, box=None):
    """x [S,3,H,W] in [0,1] (model input) -> -log variance of the Laplacian per frame (content box only)."""
    g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None].float()
    kern = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=g.dtype, device=g.device)[None, None]
    lap = F.conv2d(g, kern)[:, 0]
    out = []
    for s in range(len(x)):
        if box is not None:                                     # lap[i] is pixel i + 1; 3-px margin off the padding edge
            x1, y1, x2, y2 = [int(round(v)) for v in box[s]]
            v = lap[s, y1 + 2:max(y2 - 5, y1 + 4), x1 + 2:max(x2 - 5, x1 + 4)]
        else:
            v = lap[s]
        out.append(-float(torch.log(v.var() + 1e-12)))
    return np.array(out)


def bright_badness(x, box=None):
    g = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    out = []
    for s in range(len(x)):
        if box is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in box[s]]
            out.append(-float(torch.log(g[s, y1 + 3:max(y2 - 3, y1 + 4), x1 + 3:max(x2 - 3, x1 + 4)].mean() + 1e-4)))
        else:
            out.append(-float(torch.log(g[s].mean() + 1e-4)))
    return np.array(out)
