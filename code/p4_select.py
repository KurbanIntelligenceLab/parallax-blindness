"""P4: training-free reference selectors and multi-reference fusion (numpy; reads p4_infer.py outputs).

Selectors score every view from the BASE run (r = 0) only; the chosen view is then used as the reference of one rerun
(the sweep already holds that run). Higher score = better reference.
  conf      mean predicted confidence of the view (base run)
  attnL     VGGT global attention, layer L: mass the view's patches receive from the other views' queries (column sum of
            attn[L] without the diagonal) -- co-visibility centrality as seen by the model
  attnmL    same, matching heads only (P2 / P3 heads)
  attnxL    attnL without the reference sink: view 0's column replaced by its row, rows renormalised, symmetric sum
            (attnmxL: matching heads)
  geo       geometric co-visibility from the base prediction: share of view i's pixels that land inside view j with a
            consistent depth (5 %), symmetrised, summed over partners
  camc      camera-centre medoid: the view whose centre is closest to the others (median distance) -- "middle" view
  da3       DA3's own saddle_balanced pick (DA3 only)
Fusion of K reference runs (fuse()): each run k is mapped into run ref0's frame by the Sim(3) that aligns its camera
points to those of the anchor run at the same pixels (Umeyama on subsampled valid pixels of all views); then per view
  rotation = chordal L2 mean (SVD projection), centre = (weighted) mean, depth = weighted mean of the scaled depths,
  K = mean. Weights: uniform, or the per-view mean confidence of each run.
"""
import numpy as np
import p2b_geom as G

ATT_LAYERS = [4, 8, 10, 12, 14, 16, 20]                 # = p4_infer.ATT_LAYERS


def depth_maps(d):
    """(depth [R,S,h,w], scale) where model-grid x = scale * (j + 0.5) - 0.5."""
    if "depth" in d:
        return d["depth"], 2.0
    D = d["depth_lo"]
    return D, float(d["res"]) / D.shape[-1]


def conf_maps(d):
    return d["conf"] if "conf" in d else d["conf_lo"]


def view_points(d, r, step=2):
    """Camera points of every view of run r on a subsampled storage grid -> list of [N,3] (camera frame), pixel coords."""
    D, sc = depth_maps(d)
    S, h, w = D.shape[1:]
    ys, xs = np.mgrid[0:h:step, 0:w:step].astype(np.float64)
    X = sc * (xs + 0.5) - 0.5; Y = sc * (ys + 0.5) - 0.5
    out = []
    for s in range(S):
        z = D[r, s, ::step, ::step].astype(np.float64)
        rays = np.stack([X, Y, np.ones_like(X)], -1) @ np.linalg.inv(d["K"][r, s]).T
        out.append(rays * z[..., None])
    return out, (X, Y)


def geo_cov(d, r=0, step=4, tol=0.05):
    D, sc = depth_maps(d)
    S, h, w = D.shape[1:]
    pts, (X, Y) = view_points(d, r, step)
    box = d["box"]
    C = np.zeros((S, S))
    for i in range(S):
        Xw = G.cam_to_world(pts[i].reshape(-1, 3), d["E"][r, i])
        for j in range(S):
            if i == j:
                continue
            p, z = G.project(G.world_to_cam(Xw, d["E"][r, j]), d["K"][r, j])
            b = box[j]
            ins = (z > 1e-6) & (p[:, 0] >= b[0]) & (p[:, 0] <= b[2] - 1) & (p[:, 1] >= b[1]) & (p[:, 1] <= b[3] - 1)
            if not ins.any():
                continue
            u = np.clip(np.round((p[ins, 0] + 0.5) / sc - 0.5).astype(int), 0, w - 1)
            v = np.clip(np.round((p[ins, 1] + 0.5) / sc - 0.5).astype(int), 0, h - 1)
            zj = D[r, j, v, u].astype(np.float64)
            C[i, j] = np.mean(np.abs(z[ins] - zj) < tol * zj) * ins.mean()
    return C


def centers(E):
    return np.stack([-e[:3, :3].T @ e[:3, 3] for e in E])


def scores(d, row=None):
    """dict selector -> score [S] (higher = better reference)."""
    S = int(d["S"])
    out = {}
    cm = d["conf_mean"][0] if "conf_mean" in d else conf_maps(d)[0].astype(np.float32).reshape(S, -1).mean(1)
    out["conf"] = np.asarray(cm, np.float64)
    if "attn" in d:
        for nm in ("attn", "attnm"):
            for li, M in zip(ATT_LAYERS, d[nm]):
                M = np.asarray(M, np.float64)
                if not np.isfinite(M).all():
                    continue
                M = M.copy(); np.fill_diagonal(M, 0)
                out[f"{nm}{li}"] = M.sum(0)
                # view 0 is the reference of the base run and draws extra mass (sink); borrow its row for its column,
                # renormalise the rows, score = symmetric co-visibility
                X = M.copy(); X[1:, 0] = M[0, 1:]
                X = X / np.maximum(X.sum(1, keepdims=True), 1e-12)
                out[f"{nm}x{li}"] = (X + X.T).sum(1)
    C = geo_cov(d)
    out["geo"] = (C + C.T).sum(1)
    c = centers(d["E"][0])
    dd = np.linalg.norm(c[:, None] - c[None], axis=-1)
    out["camc"] = -np.nanmedian(np.where(np.eye(S, dtype=bool), np.nan, dd), axis=1)
    if "da3_pick" in d and int(d["da3_pick"]) >= 0:
        v = np.zeros(S); v[int(d["da3_pick"])] = 1; out["da3"] = v
    return out


# ----------------------------------------------------------------------------- fusion

def rot_mean(Rs, w=None):
    w = np.ones(len(Rs)) if w is None else np.asarray(w, np.float64)
    M = np.einsum("k,kij->ij", w, Rs)
    U, _, Vt = np.linalg.svd(M)
    Sg = np.eye(3); Sg[2, 2] = np.sign(np.linalg.det(U @ Vt))
    return U @ Sg @ Vt


def align_run(d, r, r0, step=4):
    """Sim(3) (c, R, t) mapping run r's world into run r0's world, from the same pixels' world points."""
    Pa, _ = view_points(d, r, step); Pb, _ = view_points(d, r0, step)
    A = np.concatenate([G.cam_to_world(p.reshape(-1, 3), d["E"][r, s]) for s, p in enumerate(Pa)])
    B = np.concatenate([G.cam_to_world(p.reshape(-1, 3), d["E"][r0, s]) for s, p in enumerate(Pb)])
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    return G.umeyama_sim3(A[ok], B[ok])


def fuse(d, runs, weight="uniform"):
    """Fused (E [S,3,4], K [S,3,3], depth [S,h,w] float64) from the reference runs `runs` (anchor = runs[0])."""
    S = int(d["S"])
    D, _ = depth_maps(d)
    Cf = conf_maps(d)
    sims = [(1.0, np.eye(3), np.zeros(3))] + [align_run(d, r, runs[0]) for r in runs[1:]]
    E, K, Dep = [], [], []
    for s in range(S):
        Rs, cs, ds, ws = [], [], [], []
        for (c, Rm, t), r in zip(sims, runs):
            e = d["E"][r, s]
            Rc2w = e[:3, :3].T; cen = -Rc2w @ e[:3, 3]
            Rs.append(Rm @ Rc2w); cs.append(c * Rm @ cen + t); ds.append(c * D[r, s].astype(np.float64))
            ws.append(float(Cf[r, s].astype(np.float32).mean()) if weight == "conf" else 1.0)
        ws = np.array(ws) / np.sum(ws)
        Rf = rot_mean(np.stack(Rs), ws); cf = np.einsum("k,ki->i", ws, np.stack(cs))
        E.append(np.c_[Rf.T, -Rf.T @ cf])
        K.append(np.einsum("k,kij->ij", ws, d["K"][runs, s]))
        Dep.append(np.einsum("k,khw->hw", ws, np.stack(ds)))
    return np.stack(E), np.stack(K), np.stack(Dep)


# ----------------------------------------------------------------------------- run-level self-assessment

def run_world_points(d, r, step=4):
    P, _ = view_points(d, r, step)
    return np.concatenate([G.cam_to_world(p.reshape(-1, 3), d["E"][r, s]) for s, p in enumerate(P)])


def run_consistency(d, runs, step=4):
    """[len(runs), len(runs)] disagreement between reference runs: after the Sim(3) that maps run b's per-pixel world
    points onto run a's, the median point distance divided by the median distance of run a's points to their centroid."""
    W = [run_world_points(d, r, step) for r in runs]
    n = len(runs)
    Dm = np.zeros((n, n))
    for a in range(n):
        A = W[a]; spread = np.median(np.linalg.norm(A - np.median(A, 0), axis=1))
        for b in range(n):
            if a == b:
                continue
            ok = np.isfinite(A).all(1) & np.isfinite(W[b]).all(1)
            c, Rm, t = G.umeyama_sim3(W[b][ok], A[ok])
            Dm[a, b] = np.median(np.linalg.norm(c * W[b][ok] @ Rm.T + t - A[ok], axis=1)) / max(spread, 1e-12)
    return 0.5 * (Dm + Dm.T)


def run_conf(d, r):
    """Mean confidence of the non-reference views of run r (the reference view's confidence is inflated)."""
    C = conf_maps(d)[r].astype(np.float32)
    return float(np.mean([C[s].mean() for s in range(C.shape[0]) if s != r]))
