"""P6 unit tests (CPU): weighted attention (plain / xre), score normalisation, re-registration alignment."""
import numpy as np
import torch
import torch.nn.functional as F

from p6_weight import Weighter, norm_score
from p6_infer import align_into


class FakeW(Weighter):
    """Weighter without a model: only the attention arithmetic."""
    def __init__(self, mode, bias, S):
        self.name = "vggt"; self.mode = mode; self.bias = torch.tensor(bias, dtype=torch.float32); self.S = S


def ref_masses(q, k, S, T, bias, mode):
    """Explicit reference: attention matrix after weighting, per query -> mass per key frame."""
    H, N, d = q.shape[1], q.shape[2], q.shape[3]
    L = (q[0] @ k[0].transpose(1, 2)) * d ** -0.5                      # [H, N, N]
    fq = torch.arange(N) // T; fk = torch.arange(N) // T
    B = torch.tensor(bias)[fk][None, :].expand(N, N).clone()
    B[fq[:, None] == fk[None, :]] = 0
    if mode == "plain":
        A = torch.softmax(L + B[None], -1)
    else:
        A = torch.softmax(L, -1)
        M = A.view(H, N, S, T).sum(-1)
        w = torch.exp(torch.tensor(bias))
        own = M[:, torch.arange(N), fq]
        cross = M.sum(-1) - own
        Wm = w[None, None, :].expand(H, N, S).clone()
        Wm[:, torch.arange(N), fq] = 1.0
        wcross = (M * Wm).sum(-1) - own
        f = Wm * (cross / wcross)[..., None]
        f[:, torch.arange(N), fq] = 1.0
        A = (A.view(H, N, S, T) * f[..., None]).view(H, N, N)
    return A


def test_weighted():
    torch.manual_seed(0)
    S, T, H, d = 4, 6, 2, 8
    N = S * T
    q, k, v = torch.randn(1, H, N, d), torch.randn(1, H, N, d), torch.randn(1, H, N, d)
    bias = [0.0, -1.5, 0.0, -0.7]
    for mode in ("plain", "xre"):
        w = FakeW(mode, bias, S)
        o = w._weighted(q, k, v)
        A = ref_masses(q, k, S, T, bias, mode)
        o_ref = (A @ v[0])[None]
        assert torch.allclose(o, o_ref, atol=1e-4), (mode, (o - o_ref).abs().max())
        M = A.view(H, N, S, T).sum(-1)
        A0 = torch.softmax((q[0] @ k[0].transpose(1, 2)) * d ** -0.5, -1)
        M0 = A0.view(H, N, S, T).sum(-1)
        fq = torch.arange(N) // T
        if mode == "xre":                                              # own-view and total cross mass kept
            assert torch.allclose(M[:, torch.arange(N), fq], M0[:, torch.arange(N), fq], atol=1e-5)
            assert torch.allclose(M.sum(-1), torch.ones(H, N), atol=1e-5)
        # a down-weighted frame receives less from the other frames
        others = fq != 1
        assert (M[:, others, 1] < M0[:, others, 1]).all()
        # its own queries keep their own-view logits (plain: own mass can only grow; xre: identical)
        assert (M[:, fq == 1, 1] >= M0[:, fq == 1, 1] - 1e-6).all()
    # zero bias = plain attention
    w = FakeW("plain", [0.0] * S, S)
    w.bias = torch.tensor([0.0, -1e-9, 0.0, 0.0])
    assert torch.allclose(w._weighted(q, k, v), F.scaled_dot_product_attention(q, k, v), atol=1e-4)
    # alpha -> large: frame 1 gets ~zero mass from other frames (plain)
    w = FakeW("plain", [0.0, -60.0, 0.0, 0.0], S)
    A = ref_masses(q, k, S, T, [0.0, -60.0, 0.0, 0.0], "plain")
    assert A.view(H, N, S, T).sum(-1)[:, fq != 1, 1].max() < 1e-12
    print("weighted attention OK")


def test_norm_score():
    u = np.array([1.0, 1.02, 0.98, 1.01, 3.0, 0.99])
    d = norm_score(u)
    assert d.argmax() == 4 and d[4] == 1.0 and d[[0, 1, 2, 3, 5]].max() < 0.2, d
    d0 = norm_score(np.full(8, 2.0))
    assert np.all(d0 == 0)
    assert np.all((norm_score(np.random.default_rng(0).normal(size=20)) >= 0) & (norm_score(np.random.default_rng(0).normal(size=20)) <= 1))
    print("norm_score OK")


def rand_rot(rng):
    q = rng.normal(size=4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def test_align():
    rng = np.random.default_rng(0)
    S = 6
    E = np.zeros((S, 3, 4))
    for s in range(S):
        R = rand_rot(rng); C = rng.normal(size=3)
        E[s, :, :3] = R; E[s, :, 3] = -R @ C
    # rerun = same cameras in another world frame: X' = s Q X + u  -> w2c' = [R Q^T | ...]
    Q, sc, u = rand_rot(rng), 2.5, rng.normal(size=3)
    E2 = np.zeros_like(E)
    for s in range(S):
        R = E[s, :, :3]; C = -R.T @ E[s, :, 3]
        Rn = R @ Q.T; Cn = sc * Q @ C + u
        E2[s, :, :3] = Rn; E2[s, :, 3] = -Rn @ Cn
    j = 5
    Ej = align_into(E[:j], E2[:j], E2[j])
    Rj = Ej[:, :3]; Cj = -Rj.T @ Ej[:, 3]
    Rt = E[j, :, :3]; Ct = -Rt.T @ E[j, :, 3]
    assert np.allclose(Rj, Rt, atol=1e-8) and np.allclose(Cj, Ct, atol=1e-8)
    print("align_into OK")


if __name__ == "__main__":
    test_weighted(); test_norm_score(); test_align()


def test_lap_box():
    """A padded frame: the padding edge must not enter the sharpness score."""
    from p6_weight import lap_badness
    torch.manual_seed(0)
    x = torch.ones(2, 3, 64, 64)
    tex = torch.rand(1, 3, 40, 64) * 0.2 + 0.4
    x[0, :, 12:52] = tex
    x[1, :, 12:52] = F.avg_pool2d(tex, 5, 1, 2, count_include_pad=False)
    box = np.array([[0, 12, 64, 52], [0, 12, 64, 52]], float)
    u = lap_badness(x, box)
    assert u[1] - u[0] > 1.0, u                                       # blurred frame clearly worse
    xb = x.clone(); xb[0, :, 12:52] = 0.5                                # flat content: tiny Laplacian, no edge leak
    assert lap_badness(xb, box)[0] > 10, lap_badness(xb, box)
    print("lap box OK")


if __name__ == "__main__":
    test_lap_box()
