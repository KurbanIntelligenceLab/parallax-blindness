"""RBA-select with a classical matcher (R12): refine_ba.py's decision-free relief bundle adjustment with the RAFT
correspondences replaced by a classical tracker. Question (review R1 weakness 6): RAFT is learned and smooth; if it
under-reports parallax, the decision leans toward "flat".

Modes (--matcher):
  lk          end to end. Pyramidal Lucas-Kanade (OpenCV) from frame 0 to frame k and back; a track is kept when both
              statuses are 1, it lands inside the frame and the forward-backward error is < 1 + 0.05 |flow| px (the mask
              rule refine_mc.Flow applies to RAFT). Candidates are refine_ra.textured_sample's frame-0 grid points (step 4,
              gradient > 4) without a flow mask, so the frame-0 points follow the RAFT runs' rule; then n_corr random
              survivors per frame (one rng per process, seed 0, as refine_ba).
  sift        end to end. refine_mc.sift_matches (SIFT 4000, ratio 0.75, mutual check: the SIFT classical baseline's
              matcher), its own sub-pixel keypoints (exact normalised coordinates, model depth at the nearest pixel), at
              most n_corr per frame.
  lk_at_raft  the S7 correspondence files (rba_oracle.py corr: RAFT's own frame-0 points and flow, per frame): LK from
              exactly RAFT's frame-0 points with the same check. Both RAFT and LK displacements are fitted on the points that
              survive the LK check (written to <out_root>/raft_common and <out_root>/lk_common), so the two fits differ only
              in the displacement values. The LK file also carries per-point diagnostics: per frame (k, n RAFT points, n
              common, median |q_LK - q_RAFT|, rotation misfit RAFT and LK on the common points, parallax gain gamma =
              sum(r_LK . r_RAFT) / sum |r_RAFT|^2 over common points with |r_LK - r_RAFT| < 3 px, median |r_RAFT|), r = the
              residual after each matcher's best pure rotation with a free focal (= translational parallax + noise),
              and the residual vectors themselves (float16).
Everything after the correspondences is refine_ba.main's code, copied (refine_ba.py itself is not changed): priors, Huber
solver, free fit from lam in {1, 0, -1}, fixed fits lam = 1 / 0 / -1, sigma, LR, cluster-robust SE, 3x3 region gains, gate,
classical two-view stats and the rotation fit on the same points. Decision-free only (select, lr_thresh inf): the frozen rule
is applied offline (rba_apply.py logic, r12_eval.py). One new convention: a frame with fewer than --min_frame_pts (30)
correspondences is left out of the fit (refine_ba gives such a frame no evidence); with no frame left the model depth is kept
(gate 0, no rba_hyp). rba_info[:, 0] holds the actual frame index of each fitted frame.
Output per sequence: the small fields only (no depth maps; refine_ba's field names) plus match_n [V-1 x 4] (frame, candidates,
after the check, used) and match_s; --save_full writes the whole model npz like refine_ba.py (decision-free: depth unchanged),
for the rba_apply.py check. Unit tests: test_refine_ba_match.py (with a fake flow the shared pipeline reproduces
refine_ba.main's fields bit for bit)."""
import argparse, glob, json, os, time
import numpy as np
import cv2
from scipy.optimize import least_squares
import refine_ba as rb
from refine_mc import load_frames, quat_to_R, pose_error, sift_matches
from refine_ra import textured_sample, rotation_free_focal

LK_PARAMS = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01),
                 minEigThreshold=1e-4)
SMALL = ["rba_gate", "rba_hyp", "rba_hyp_params", "rba_regions", "rba_regions_cost", "rba_lam_se", "rba_params", "rba_info",
         "cls_stats", "ra_flag", "rba_decision", "ra_pose_err"]


# ----------------------------------------------------------------------------- matchers

def lk_track(im0, imk, p0):
    """LK 0 -> k and back from the points p0 [n, 2]; returns q [n, 2] and the keep mask (statuses, inside, fb check)."""
    if len(p0) == 0:
        return np.zeros((0, 2)), np.zeros(0, bool)
    g0, gk = cv2.cvtColor(im0, cv2.COLOR_RGB2GRAY), cv2.cvtColor(imk, cv2.COLOR_RGB2GRAY)
    pts = np.ascontiguousarray(p0, dtype=np.float32).reshape(-1, 1, 2)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, gk, pts, None, **LK_PARAMS)
    pb, stb, _ = cv2.calcOpticalFlowPyrLK(gk, g0, p1, None, **LK_PARAMS)
    q, pb = p1.reshape(-1, 2).astype(np.float64), pb.reshape(-1, 2).astype(np.float64)
    h, w = g0.shape
    fb = np.linalg.norm(pb - p0, axis=1); fl = np.linalg.norm(q - p0, axis=1)
    ok = ((st.ravel() == 1) & (stb.ravel() == 1) & np.isfinite(q).all(1) & np.isfinite(fb)
          & (q[:, 0] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] >= 0) & (q[:, 1] <= h - 1) & (fb < 1.0 + 0.05 * fl))
    return q, ok


class LKMatcher:
    """Textured frame-0 grid points (refine_ra.textured_sample without a flow mask), LK-tracked with the check."""
    name = "lk"

    def frame0(self, im0):
        self.cand = textured_sample(im0, np.ones(im0.shape[:2], bool))

    def __call__(self, im0, imk):
        q, ok = lk_track(im0, imk, self.cand)
        return self.cand[ok], q[ok], (len(self.cand), int(ok.sum()))


class SiftMatcher:
    """refine_mc.sift_matches (SIFT 4000, ratio 0.75, mutual check); fewer than 30 matches -> none."""
    name = "sift"

    def frame0(self, im0):
        pass

    def __call__(self, im0, imk):
        p0, p1 = sift_matches(im0, imk)
        if p0 is None:
            return np.zeros((0, 2)), np.zeros((0, 2)), (0, 0)
        return p0, p1, (len(p0), len(p0))


class FlowMatcher:
    """refine_ba's own correspondences from a dense flow object (fl [h, w, 2], ok [h, w]); for the unit test."""
    name = "flow"

    def __init__(self, flow):
        self.flow = flow

    def frame0(self, im0):
        pass

    def __call__(self, im0, imk):
        fl, ok = self.flow(im0, imk)
        fl_np, ok_np = fl.cpu().numpy(), ok.cpu().numpy()
        p0 = textured_sample(im0, ok_np)
        q = p0 + fl_np[p0[:, 1].astype(int), p0[:, 0].astype(int)].astype(np.float64)
        return p0, q, (len(p0), len(p0))


MATCHERS = {"lk": LKMatcher, "sift": SiftMatcher}


# ----------------------------------------------------------------------------- the shared fit (refine_ba.main, decision-free)

def frame_data(p0, q, f0, c, rho0p, pc):
    """refine_ba's data tuple for one frame. Exact normalised coordinates of p0 (bit-identical to refine_ba's U[yi, xi] for
    its integer grid points); rho0p = model inverse depth at the points."""
    u, v = (p0[:, 0] - c[0]) / f0, (p0[:, 1] - c[1]) / f0
    return (u, v, rho0p, pc[0] * u + pc[1] * v + pc[2], q, f0, c)


def region_ids(p0, G, ih, iw):
    return np.minimum(G - 1, (p0[:, 1] * G / ih).astype(int)) * G + np.minimum(G - 1, (p0[:, 0] * G / iw).astype(int))


def nearest(rho0, p0):
    ih, iw = rho0.shape
    xi = np.clip(np.rint(p0[:, 0]), 0, iw - 1).astype(int); yi = np.clip(np.rint(p0[:, 1]), 0, ih - 1).astype(int)
    return rho0[yi, xi]


def model_cams(z, frames):
    """refine_ba's camera inits (the model's relative cameras) for the given frame indices."""
    Rm = [quat_to_R(qq) for qq in z["cam_quats"].astype(np.float64)]
    out = []
    for k in frames:
        Rk = Rm[k].T @ Rm[0]; tk = Rm[k].T @ (z["cam_trans"][0] - z["cam_trans"][k])
        out.append(np.r_[cv2.Rodrigues(Rk)[0].ravel(), tk])
    return out


def rba_fit(data, rids, rot, fidx, cam_model, hw, a):
    """refine_ba.main from the free fit to the saved fields, --decision select (copied; lr_thresh must be inf, so the output
    depth is the model's). Returns the fields and the free fit's cameras."""
    nf = len(data); ih, iw = hw; G = max(a.regions, 1)
    pri = {"lam_sd": a.lam_sd, "fs_sd": a.fs_sd, "w": 1.0}
    starts = []
    for lam0 in (1.0, 0.0, -1.0):
        starts.append(np.r_[lam0, 0, 0, 0, np.concatenate(cam_model)])
    best = None
    for x0 in starts:
        try:
            r = rb.solve(data, nf, x0, pri)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    lam, da, db, lfs, cams = rb.unpack(best.x, nf)
    errs = rb.per_frame_err(best.x, data, nf)
    evid = [(er > a.rot_abs_px) and (er > e + a.rot_margin_px) for (er, _), e in zip(rot, errs)]
    fit_ok = float(np.median(errs)) <= a.fit_max_px
    gate = bool(any(evid) and fit_ok)
    out = {}
    hyp = {}
    for h in (1.0, 0.0, -1.0):
        fits = []
        for x0 in (np.r_[h, best.x[1:]], np.r_[h, 0, 0, 0, np.concatenate(cam_model)]):
            try:
                fits.append(rb.solve(data, nf, x0, pri, max_nfev=a.hyp_nfev, lam_fix=h).x)
            except Exception:
                pass
        fits = fits or [np.r_[h, best.x[1:]]]
        costs = [rb.data_cost(x, data, nf) for x in fits]
        j = int(np.argmin([cc[0] for cc in costs]))
        hyp[h] = (fits[j], costs[j][0], costs[j][1])
    rmin = min(hyp.values(), key=lambda t: t[1])[2]
    sig = max(1.4826 * float(np.median(np.abs(rmin))), 0.1)
    lr = {h: 2 * (hyp[1.0][1] - hyp[h][1]) / sig ** 2 for h in (0.0, -1.0)}
    se = rb.lam_se(best.x, data, nf, (ih, iw))
    out["rba_lam_se"] = np.array([lam, se], dtype=np.float32)
    if G > 1:
        K = G * G
        cnt = np.bincount(np.concatenate(rids), minlength=K)
        lo = np.r_[np.full(K, -2.0), -np.inf, -np.inf, np.log(0.8), -np.inf * np.ones(6 * nf)]
        hi = np.r_[np.full(K, 3.0), np.inf, np.inf, np.log(1.25), np.inf * np.ones(6 * nf)]
        x0 = np.clip(np.r_[np.full(K, lam), best.x[1:]], lo + 1e-9, hi - 1e-9)
        try:
            rk = least_squares(rb.residuals_regions, x0, args=(data, rids, nf, K, pri), loss="huber", f_scale=1.0,
                               method="trf", max_nfev=a.hyp_nfev, x_scale="jac", bounds=(lo, hi))
            lamk, ck = rk.x[:K], 2 * rk.cost
        except Exception:
            lamk, ck = np.full(K, np.nan), np.nan
        out["rba_regions"] = np.c_[lamk, cnt].astype(np.float32)
        out["rba_regions_cost"] = np.float32(ck)
    pick = max(lr, key=lr.get)
    change = gate and lr[pick] > a.lr_thresh
    assert not change, "decision-free runs only (lr_thresh inf)"
    out["rba_hyp"] = np.array([rb.data_cost(best.x, data, nf)[0], hyp[1.0][1], hyp[0.0][1], hyp[-1.0][1], sig,
                               lr[0.0], lr[-1.0], len(rmin)], dtype=np.float32)
    out["rba_hyp_params"] = np.array([[h, hyp[h][0][1], hyp[h][0][2], np.exp(hyp[h][0][3])] for h in (1.0, 0.0, -1.0)],
                                     dtype=np.float32)
    flag = 0
    if any(evid) and not fit_ok:
        flag = 2
    elif gate and not change:
        flag = 3
    out["ra_flag"] = np.int8(flag); out["rba_gate"] = np.int8(gate)
    out["rba_decision"] = np.float32(1.0)
    out["rba_params"] = np.array([lam, da, db, np.exp(lfs), best.cost], dtype=np.float32)
    out["rba_info"] = np.array([[fidx[k], rot[k][0], errs[k], float(evid[k])] for k in range(nf)], dtype=np.float32)
    return out, cams


def pose_errors(sd, cams, fidx):
    mp = os.path.join(sd, "meta.json")
    if not os.path.exists(mp):
        return None
    import ast
    m = json.load(open(mp))
    if "cams" not in m:
        return None
    cs = m["cams"] if isinstance(m["cams"], list) else ast.literal_eval(m["cams"])
    pe = [(k,) + pose_error(cv2.Rodrigues(cams[j, :3].reshape(3, 1))[0], cams[j, 3:], np.array(cs[k]["R_cw"]),
                            np.array(cs[k]["t_cw"])) for j, k in enumerate(fidx)]
    return np.array(pe, dtype=np.float32)


def fit_frames(sd, frames, cam_all, hw, f0, c, a):
    """frames: list of (k, p0, q, rho0p). Builds refine_ba's per-frame inputs (frames with < min_frame_pts points left out),
    fits, and returns the fields (None-safe: no frame left -> gate 0, model kept)."""
    G = max(a.regions, 1); ih, iw = hw
    data, rids, rot, cls, fidx, cam_model = [], [], [], [], [], []
    for k, p0, q, rho0p in frames:
        if len(p0) < a.min_frame_pts:
            continue
        data.append(frame_data(p0, q, f0, c, rho0p, cam_all["pc"]))
        rids.append(region_ids(p0, G, ih, iw))
        cls.append(rb.classical_stats(p0, q, f0, c))
        rot.append(rotation_free_focal(p0, q, f0, c) if len(p0) >= 30 else (0.0, f0))
        fidx.append(k); cam_model.append(cam_all["cams"][k])
    if not data:
        return {"ra_flag": np.int8(0), "rba_gate": np.int8(0), "rba_decision": np.float32(1.0)}
    out, cams = rba_fit(data, rids, rot, fidx, cam_model, hw, a)
    out["cls_stats"] = np.array(cls, dtype=np.float32)
    pe = pose_errors(sd, cams, fidx)
    if pe is not None:
        out["ra_pose_err"] = pe
    return out


def run_matched(z, sd, ims, matcher, a, rng):
    """End-to-end mode: correspondences from the matcher, refine_ba's subsample (rng per process) and fit."""
    D0, f0, c, U, V, rho0, pc = rb.frame0_grid(z)
    ih, iw = D0.shape
    t0 = time.time()
    matcher.frame0(ims[0])
    frames, mn, tm = [], [], 0.0
    for k in range(1, len(ims)):
        tt = time.time()
        p0, q, (n_cand, n_ok) = matcher(ims[0], ims[k])
        tm += time.time() - tt
        if len(p0) > a.n_corr:
            sel = rng.choice(len(p0), a.n_corr, replace=False)
            p0, q = p0[sel], q[sel]
        frames.append((k, p0, q, nearest(rho0, p0)))
        mn.append((k, n_cand, n_ok, len(p0)))
    cam_all = {"pc": pc, "cams": dict(zip(range(1, len(ims)), model_cams(z, range(1, len(ims)))))}
    out = fit_frames(sd, frames, cam_all, (ih, iw), f0, c, a)
    out["match_n"] = np.array(mn, dtype=np.int32).reshape(-1, 4)
    out["match_s"] = np.float32(tm); out["ra_runtime_s"] = np.float32(time.time() - t0)
    return out


def rot_residuals(p0, p1, f, c):
    """Residual vectors p1 - K R K^-1 p0 of the best pure rotation for focal f (refine_ra.rotation_free_focal's fit)."""
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]]); Ki = np.linalg.inv(K)
    r0 = (Ki @ np.c_[p0, np.ones(len(p0))].T).T; r0 /= np.linalg.norm(r0, axis=1, keepdims=True)
    r1 = (Ki @ np.c_[p1, np.ones(len(p1))].T).T; r1 /= np.linalg.norm(r1, axis=1, keepdims=True)
    Uu, _, Vt = np.linalg.svd(r1.T @ r0)
    R = Uu @ np.diag([1, 1, np.linalg.det(Uu @ Vt)]) @ Vt
    qq = (K @ (R @ r0.T)).T; qq = qq[:, :2] / qq[:, 2:3]
    return p1 - qq


def run_at_raft(corr_file, a):
    """lk_at_raft mode: (fields for RAFT on the common points, fields for LK on the common points + diagnostics)."""
    d = np.load(corr_file, allow_pickle=True)
    sd = str(d["seq_dir"]); f0, c, pc = float(d["f0"]), d["c"].astype(np.float64), d["pc"]
    ih, iw = [int(x) for x in d["hw"]]
    ims = load_frames(sd, a.res, hw=(ih, iw))
    t0 = time.time()
    fr_raft, fr_lk, mn, diag, rr, rl, i = [], [], [], [], [], [], 0
    for kk, n in enumerate(d["n"]):
        k = kk + 1
        p0 = d["p0"][i:i + n].astype(np.float64); qr = p0 + d["fl"][i:i + n].astype(np.float64)
        rho0p = 1.0 / np.maximum(d["d0"][i:i + n].astype(np.float64), 1e-6); i += n
        ql, ok = lk_track(ims[0], ims[k], p0)
        p0c, qrc, qlc, rhoc = p0[ok], qr[ok], ql[ok], rho0p[ok]
        fr_raft.append((k, p0c, qrc, rhoc)); fr_lk.append((k, p0c, qlc, rhoc))
        mn.append((k, int(n), int(ok.sum()), int(ok.sum())))
        row = [k, int(n), int(ok.sum())] + [np.nan] * 5
        if ok.sum() >= 30:
            er_r, f_r = rotation_free_focal(p0c, qrc, f0, c); er_l, f_l = rotation_free_focal(p0c, qlc, f0, c)
            r_r, r_l = rot_residuals(p0c, qrc, f_r, c), rot_residuals(p0c, qlc, f_l, c)
            m = np.linalg.norm(r_l - r_r, axis=1) < 3.0
            den = float(np.sum(r_r[m] ** 2))
            row[3:] = [float(np.median(np.linalg.norm(qlc - qrc, axis=1))), er_r, er_l,
                       float(np.sum(r_l[m] * r_r[m]) / den) if den > 0 else np.nan,
                       float(np.median(np.linalg.norm(r_r, axis=1)))]
            rr.append(r_r.astype(np.float16)); rl.append(r_l.astype(np.float16))
        else:
            rr.append(np.zeros((0, 2), np.float16)); rl.append(np.zeros((0, 2), np.float16))
        diag.append(row)
    cm = d["cam_model"].astype(np.float64)
    cam_all = {"pc": pc, "cams": {kk + 1: cm[kk] for kk in range(len(cm))}}
    out_r = fit_frames(sd, fr_raft, cam_all, (ih, iw), f0, c, a)
    out_l = fit_frames(sd, fr_lk, cam_all, (ih, iw), f0, c, a)
    for o in (out_r, out_l):
        o["match_n"] = np.array(mn, dtype=np.int32).reshape(-1, 4)
        o["ra_runtime_s"] = np.float32(time.time() - t0)
    out_l["pp_frame"] = np.array(diag, dtype=np.float32)
    out_l["pp_n"] = np.array([len(x) for x in rr], dtype=np.int32)
    out_l["pp_r_raft"] = np.concatenate(rr) if rr else np.zeros((0, 2), np.float16)
    out_l["pp_r_lk"] = np.concatenate(rl) if rl else np.zeros((0, 2), np.float16)
    return sd, str(d["key"]), out_r, out_l


# ----------------------------------------------------------------------------- driver

def save_small(of, sd, fields, extra):
    keep = {k: v for k, v in fields.items()}
    keep.update(extra); keep["seq_dir"] = sd
    np.savez_compressed(of, **keep)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--matcher", required=True, help="lk | sift | lk_at_raft")
    ap.add_argument("--seq_list", default=None); ap.add_argument("--corr_list", default=None)
    ap.add_argument("--in_root", default=None); ap.add_argument("--model", default="vggt")
    ap.add_argument("--out_root", required=True); ap.add_argument("--out_model", default=None)
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--n_corr", type=int, default=1500)
    ap.add_argument("--lam_sd", type=float, default=0.5); ap.add_argument("--fs_sd", type=float, default=0.1)
    ap.add_argument("--rot_margin_px", type=float, default=0.3); ap.add_argument("--rot_abs_px", type=float, default=0.8)
    ap.add_argument("--fit_max_px", type=float, default=1.5)
    ap.add_argument("--lr_thresh", type=float, default=float("inf")); ap.add_argument("--hyp_nfev", type=int, default=100)
    ap.add_argument("--regions", type=int, default=3)
    ap.add_argument("--min_frame_pts", type=int, default=30)
    ap.add_argument("--save_full", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--skip_existing", action="store_true"); ap.add_argument("--log_every", type=int, default=25)
    a = ap.parse_args(argv)
    assert a.lr_thresh == float("inf"), "decision-free runs only; apply the frozen rule offline"
    rng = np.random.default_rng(0)
    n_ok = n_err = 0
    if a.matcher == "lk_at_raft":
        files = [l.strip() for l in open(a.corr_list) if l.strip()][a.shard::a.n_shards]
        dr, dl = os.path.join(a.out_root, "raft_common"), os.path.join(a.out_root, "lk_common")
        os.makedirs(dr, exist_ok=True); os.makedirs(dl, exist_ok=True)
        print(f"[refine_ba_match] lk_at_raft n={len(files)} args={vars(a)}", flush=True)
        for i, f in enumerate(files):
            of_r, of_l = os.path.join(dr, os.path.basename(f)), os.path.join(dl, os.path.basename(f))
            if a.skip_existing and os.path.exists(of_r) and os.path.exists(of_l):
                continue
            try:
                sd, key, out_r, out_l = run_at_raft(f, a)
            except Exception as e:
                n_err += 1; print(f"  ERR {os.path.basename(f)[-80:]}: {e!r}", flush=True); continue
            save_small(of_r, sd, out_r, {"matcher": "raft_common", "ra_start": "rba_raft_common"})
            save_small(of_l, sd, out_l, {"matcher": "lk_at_raft", "ra_start": "rba_lk_at_raft"})
            n_ok += 1
            if i % a.log_every == 0:
                print(f"  {i}/{len(files)} {key[-55:]} n={out_l['match_n'][:, 1:3].tolist()} gate r/l="
                      f"{int(out_r['rba_gate'])}/{int(out_l['rba_gate'])} {float(out_l['ra_runtime_s']):.1f}s", flush=True)
        print(f"[refine_ba_match] done ok={n_ok} err={n_err}", flush=True)
        return
    matcher = MATCHERS[a.matcher]()
    out_dir = os.path.join(a.out_root, a.out_model or a.model); os.makedirs(out_dir, exist_ok=True)
    seqs = [l.strip() for l in open(a.seq_list) if l.strip()][a.shard::a.n_shards]
    print(f"[refine_ba_match] matcher={a.matcher} n_seq={len(seqs)} lk={LK_PARAMS} args={vars(a)}", flush=True)
    for i, sd in enumerate(seqs):
        key = sd.rstrip("/").replace("/", "__")[-180:]
        src = os.path.join(a.in_root, a.model, key + ".npz"); of = os.path.join(out_dir, key + ".npz")
        if (a.skip_existing and os.path.exists(of)) or not os.path.exists(src):
            continue
        try:
            z = dict(np.load(src, allow_pickle=True))
            D0 = z["depth_z"][0]
            ims = load_frames(sd, a.res, hw=D0.shape)
            out = run_matched(z, sd, ims, matcher, a, rng)
        except Exception as e:
            n_err += 1; print(f"  ERR {key[-80:]}: {e!r}", flush=True); continue
        extra = {"matcher": matcher.name, "ra_start": "rba_" + matcher.name}
        if "runtime_s" in z:
            extra["runtime_s"] = z["runtime_s"]
        if a.save_full:
            z.update(out); z.update(extra); np.savez_compressed(of, **z)
        else:
            save_small(of, str(z.get("seq_dir", sd)), out, extra)
        n_ok += 1
        if i % a.log_every == 0:
            info = out.get("rba_info")
            print(f"  {i}/{len(seqs)} {key[-55:]} n={out['match_n'][:, 1:].tolist()} flag={int(out['ra_flag'])} "
                  f"rot={np.round(info[:, 1], 2).tolist() if info is not None else '-'} "
                  f"{float(out['match_s']):.2f}/{float(out['ra_runtime_s']):.1f}s", flush=True)
    print(f"[refine_ba_match] done ok={n_ok} err={n_err}", flush=True)


if __name__ == "__main__":
    main()
