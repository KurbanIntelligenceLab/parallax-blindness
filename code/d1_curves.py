"""D1: print catch vs scene loss curves for RBA-select and the classical plane tests of Table 2 (VGGT; OOD v2 test, TUM / ETH3D).

Descriptive analysis of the saved compact tables (rigor_extract.py) on the local CPU. No rule is selected and no threshold of the
method changes: this is exploration on a test set that was already read many times. Thresholds picked here on test labels are
optimistic; the transfer test (threshold set on one dataset, applied to the other) is the fairer view.

Decision view, as R9 sec. 3 (rigor_tables.sec_detect): a family flattens a sequence when its score >= threshold (higher = more
print-like; -inf = the family never fires there: gate closed, statistic undefined). Positives = prints (TPR = prints flattened),
negatives = scene twins with GT relief >= 0.02 (FPR = scenes flattened), third count = scene twins (GT relief >= 0.02) at s = 0,
i.e. a purely rotating camera (rotation-only flattening). Bands: small 0 < s < 0.04 (s = 0.01, 0.02), large s >= 0.04, and s = 0.01.
Ties as in R9: a tie group enters or leaves as a whole (roc_points / tpr_at_fpr: no interpolation, no random split); AUC counts ties
half (auc_ties). TPR at FPR f = the largest TPR over thresholds whose FPR <= f. CIs: bootstrap over physical scenes (ood_scenes.py
clusters, within a dataset), 2,000 draws, seed 0, the same draws for every family (paired differences); the threshold is re-picked
in every draw.

Families (gated ones use the paper's F9 gate, f9_fitcheck.gate_f9 with c = 0, main; and the pre-F9 frozen gate that Table 2's
classical rows and R9 used, "frozen" files):
  RBA tau       gate & LR0 >= LR-1 & max 3x3 region gain < 0.3; score LR0 (tau swept, lam_max frozen); frozen point tau = 5000
  RBA lam_max   gate & LR0 > 5000 & LR0 >= LR-1 & region gain defined; score -max region gain (lam_max swept, tau frozen)
  SIFT + gate   gate & SIFT off-plane fraction defined; score -fraction (flat when fraction < tc); Table 2 point tc = 0.1
  RAFT + gate   gate & RAFT off-plane fraction (frame with the largest rotation misfit) defined; score -fraction; Table 2 tc = 0.01
  SIFT          ungated SIFT off-plane fraction; Table 2 point tc = 0.1
  RAFT H        ungated RAFT homography inlier ratio (flat when ratio >= t)

Usage: python3 d1_curves.py [--data DIR] [--cams F] [--rotctrl F] [--r9 DIR] [--out DIR] [--boot 2000]"""
import argparse, csv, json, os, sys, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rigor_tables as R                                   # noqa: E402
from f9_fitcheck import add_cams, gate_f9                  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SETS = ("oodtum", "oodeth")
SNAME = {"oodtum": "TUM", "oodeth": "ETH3D"}
BANDS = {"small": lambda s: (s > 0) & (s < 0.04), "large": lambda s: s >= 0.04, "s0.01": lambda s: s == 0.01}
BLAB = {"small": "0 < s < 0.04", "large": "s >= 0.04", "s0.01": "s = 0.01"}
FPRS = (0.005, 0.01, 0.02, 0.05)
FAMS = ("RBA tau", "RBA lam_max", "SIFT + gate", "RAFT + gate", "SIFT", "RAFT H")
GATED = ("RBA tau", "RBA lam_max", "SIFT + gate", "RAFT + gate")
NINF = -np.inf


# ----------------------------------------------------------------------------- scores and named points

def raft_stats(T):
    """cls_stats at the frame with the largest pure-rotation misfit (as rigor_tables.detection_scores and baseline_eval)."""
    k = np.nanargmax(np.where(np.isnan(T["info"][:, :, 1]), -1, T["info"][:, :, 1]), axis=1)
    return T["cls_stats"][np.arange(T["n"]), k]


def gates(T):
    return {"f9": gate_f9(T, 0.0)[0], "frozen": T["gate"] == 1}


def family_scores(T, g):
    """Family -> score (higher = more print-like, -inf = never flattens) under gate g."""
    rm, cs = R.rmax_of(T), raft_stats(T)
    lr0, lrm, sift, opf, rh = T["lr0"], T["lrm"], T["sift_opf"], cs[:, 5], cs[:, 0]
    with np.errstate(invalid="ignore"):
        order = lr0 >= lrm
        return {"RBA tau": np.where(g & order & (rm < R.LAM_MAX), lr0, NINF),
                "RBA lam_max": np.where(g & order & (lr0 > R.TAU) & np.isfinite(rm), -rm, NINF),
                "SIFT + gate": np.where(g & np.isfinite(sift), -sift, NINF),
                "RAFT + gate": np.where(g & np.isfinite(opf), -opf, NINF),
                "SIFT": np.where(np.isfinite(sift), -sift, NINF),
                "RAFT H": np.where(np.isfinite(rh), rh, NINF)}


RAFT_DEV = {"thr": None}      # RAFT + gate threshold picked on ooddev by the house criterion over the full sweep (set in main)


def named_points(T, G):
    """Marked operating points: the frozen rule (F9 gate, as the paper's RBA-select row) and Table 2's classical thresholds, each with
    the gate Table 2 used (frozen gate for the classical rows) and with the F9 gate; and the RAFT + gate threshold the house criterion
    picks on ooddev when the whole sweep is searched (Table 2's grid started at tc = 0.01)."""
    cs = raft_stats(T)
    with np.errstate(invalid="ignore"):
        sift_lt, opf_lt = T["sift_opf"] < 0.1, cs[:, 5] < 0.01
        opf_dev = (-cs[:, 5] >= RAFT_DEV["thr"]) if RAFT_DEV["thr"] is not None else np.zeros(T["n"], bool)
    return {"RBA-select (frozen rule, F9 gate) = Table 2": ("RBA tau", R.flat_final(T, g=G["f9"])),
            "RBA-select, pre-F9 gate (R9)": ("RBA tau", R.flat_final(T, g=G["frozen"])),
            "SIFT + gate, tc 0.1, frozen gate = Table 2": ("SIFT + gate", G["frozen"] & sift_lt),
            "SIFT + gate, tc 0.1, F9 gate": ("SIFT + gate", G["f9"] & sift_lt),
            "RAFT + gate, tc 0.01, frozen gate = Table 2": ("RAFT + gate", G["frozen"] & opf_lt),
            "RAFT + gate, tc 0.01, F9 gate": ("RAFT + gate", G["f9"] & opf_lt),
            "SIFT, tc 0.1 = Table 2": ("SIFT", sift_lt),
            "RAFT + gate, dev pick on the full sweep, F9 gate": ("RAFT + gate", G["f9"] & opf_dev)}


# ----------------------------------------------------------------------------- ROC with per-cluster counts (bootstrap)

class Curve:
    """ROC of one score on one band (positives, negatives) with per-cluster cumulative counts: any cluster-resampling weight matrix
    W (draws x clusters) gives TP / FP counts at every distinct finite threshold (descending) by one matrix product."""

    def __init__(self, score, pos, neg, cid, C, u=None):
        """u: common descending threshold grid (must contain every finite score of pos | neg); default: their distinct values."""
        fin = np.isfinite(score)
        self.u = np.unique(score[(pos | neg) & fin])[::-1] if u is None else u
        U = len(self.u)
        b = np.searchsorted(-self.u, -np.where(fin, score, 0.0))

        def cum(m):
            M = np.zeros((C, U + 1))
            mm = m & fin
            np.add.at(M, (cid[mm], b[mm]), 1.0)
            return np.cumsum(M[:, :U], axis=1)
        self.cP, self.cN = cum(pos), cum(neg)
        self.nP = np.bincount(cid[pos], minlength=C).astype(float)
        self.nN = np.bincount(cid[neg], minlength=C).astype(float)
        self.U = U

    def counts(self, W):
        return W @ self.cP, W @ self.cN, W @ self.nP, W @ self.nN

    def at_fpr(self, W, f):
        """TPR, FPR and threshold at the largest threshold set whose FPR <= f, per row of W."""
        n = len(W); r = np.arange(n)
        if self.U == 0:
            return np.zeros(n), np.zeros(n), np.full(n, np.inf)
        TP, FP, P, N = self.counts(W)
        k = (FP <= f * N[:, None] + 1e-9).sum(1) - 1          # FP is non-decreasing along the thresholds: a prefix
        kk = np.maximum(k, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            tp = np.where(k >= 0, TP[r, kk], 0.0) / P
            fp = np.where(k >= 0, FP[r, kk], 0.0) / N
        bad = (P == 0) | (N == 0)
        tp[bad] = np.nan; fp[bad] = np.nan
        return tp, fp, np.where(k >= 0, self.u[kk], np.inf)

    def k_at_fpr(self, W, f):
        """Index of the largest threshold set whose FPR <= f (-1: none), per row of W."""
        if self.U == 0:
            return np.full(len(W), -1)
        _, FP, _, N = self.counts(W)
        return (FP <= f * N[:, None] + 1e-9).sum(1) - 1

    def rates_at_k(self, W, k):
        """TPR, FPR at threshold index k (per row of W; k = -1: nothing flattened)."""
        n = len(W); r = np.arange(n)
        if self.U == 0:
            return np.zeros(n), np.zeros(n)
        TP, FP, P, N = self.counts(W)
        kk = np.maximum(k, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            tp = np.where(k >= 0, TP[r, kk], 0.0) / P
            fp = np.where(k >= 0, FP[r, kk], 0.0) / N
        return tp, fp

    def at_tpr(self, W, t):
        """Smallest FPR that flattens at least the share t (per row) of the prints; NaN when no threshold reaches it."""
        n = len(W); r = np.arange(n)
        if self.U == 0:
            return np.full(n, np.nan)
        TP, FP, P, N = self.counts(W)
        reach = TP >= t[:, None] * P[:, None] - 1e-9
        has = reach.any(1); k = reach.argmax(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            fp = FP[r, k] / N
        fp[~has | (N == 0) | (P == 0)] = np.nan
        return fp

    def points(self):
        if self.U == 0:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        TP, FP, P, N = self.counts(np.ones((1, self.cP.shape[0])))
        return self.u, TP[0] / P[0], FP[0] / N[0]


def boot_weights(C, B, seed=0):
    draws = np.random.default_rng(seed).integers(0, C, size=(B, C))
    return np.stack([np.bincount(d, minlength=C) for d in draws]).astype(float)


def chunked(fn, W, size=250):
    outs = [fn(W[i:i + size]) for i in range(0, len(W), size)]
    if isinstance(outs[0], tuple):
        return tuple(np.concatenate([o[j] for o in outs]) for j in range(len(outs[0])))
    return np.concatenate(outs)


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)


def mean_ci(labels, m, v, B):
    """Cluster bootstrap of mean(v[m]) (fixed decision), as rigor_tables.Boot."""
    bt = R.Boot(labels, B=B, seed=0)
    d = bt.diff(m, v.astype(float), np.zeros(len(v)))
    return d["diff"], d["lo"], d["hi"]


# ----------------------------------------------------------------------------- Table 2 style metrics

def t2_metrics(Ts, flat):
    """Table 2 columns: prints read as 3D (%) at 0 < s < 0.04 (n-weighted s 0.01 / 0.02) and s >= 0.04; scene cost (pp) pooled s > 0,
    at s = 0.01 and worst level (>= 30 scenes); rotation-only scenes (s = 0, GT relief >= 0.02): P(3D) drop (pp) and share flattened (%)."""
    q = R.q_flat(Ts, flat); M = R.test_metrics(Ts, q)
    lo = [0.01, 0.02]
    plo = sum(M["print"][x] * M["n_print"][x] for x in lo) / sum(M["n_print"][x] for x in lo)
    s0 = R.is_scene(Ts) & (Ts["s"] == 0)
    b3, o3 = Ts["q"] > 0.5, q > 0.5
    return {"print3d_small": 100 * plo, "print3d_large": 100 * M["print_hi"], "scene_cost_pooled": 100 * M["scene_drop"],
            "scene_cost_s0.01": 100 * (M["scene_base"][0.01] - M["scene"][0.01]), "scene_cost_worst": 100 * M["scene_drop_worst"],
            "rot_p3d_drop": 100 * float(b3[s0].mean() - o3[s0].mean()), "rot_flattened": 100 * float(flat[s0].mean()),
            "n_rot": int(s0.sum())}


TABLE2 = {   # Table 2 (paper/latex/tables/tab2_baselines.tex), TUM / ETH3D: prints 3D small, large; scene cost pooled, s = 0.01 (worst^c); rotations
    "RBA-select (frozen rule, F9 gate) = Table 2": [(65, 47), (19, 17), (0.8, 0.5), (1.9, 4.1), (0, 0.6)],
    "SIFT + gate, tc 0.1, frozen gate = Table 2": [(56, 52), (24, 37), (0.0, 0.5), (0.0, 1.4), (0, 0)],
    "RAFT + gate, tc 0.01, frozen gate = Table 2": [(None, None), (23, 29), (1.4, 0.3), (8.1, 4.1), (0, 0)],
    "SIFT, tc 0.1 = Table 2": [(17, 39), (19, 35), (0.0, 0.5), (0.0, 4.1), (72, 44)],
}


# ----------------------------------------------------------------------------- loading

def load(A):
    T = R.load_test(A, "vggt")
    T = add_cams(T, A.cams)
    assert T["cams_missing"] == 0, T["cams_missing"]
    return {st: R.sub(T, T["set"] == st) for st in SETS}


def load_rotctrl(path, cams):
    """f1_rotctrl (rendered pure-rotation twins, 2-20 deg, s = 0), as f9_fitcheck.rotctrl_table; no SIFT statistic exists there."""
    Z = dict(np.load(path)); n = len(Z["item"])
    T = {k: v for k, v in Z.items() if len(v) == n} | {"n": n}
    T["lr0"], T["lrm"] = T["hyp"][:, 5], T["hyp"][:, 6]
    add_cams(T, cams)
    return T


def write_csv(path, header, rows):
    R.write_csv(path, header, [[round(x, 5) if isinstance(x, float) and np.isfinite(x) else ("" if isinstance(x, float) else x) for x in r]
                               for r in rows])


# ----------------------------------------------------------------------------- reproduction checks

def reproduce(S, A, log):
    """R9 AUCs (s >= 0.04), R9 calibration transfer, and Table 2's marked points from this code path."""
    out = {"auc": [], "transfer": [], "table2": []}
    ref = {}
    with open(os.path.join(A.r9, "detect_auc.csv")) as f:
        for r in csv.DictReader(f):
            if r["group"] == "s>=0.04":
                ref[(r["set"], r["score"])] = float(r["auc"])
    alias = {"RBA: LR0 (gate, LR order, region rule)": "RBA tau", "RBA: -max region gain (gate, LR0 > tau)": "RBA lam_max",
             "RAFT off-plane + our gate": "RAFT + gate", "SIFT off-plane fraction (-)": "SIFT", "RAFT homography inlier ratio": "RAFT H"}
    for st in SETS:
        Ts = S[st]; sc9 = R.detection_scores(Ts); mine = family_scores(Ts, Ts["gate"] == 1)
        P_, N_ = (Ts["cls"] == "print") & (Ts["s"] >= 0.04), R.is_scene(Ts) & (Ts["s"] >= 0.04)
        for nm, v in sc9.items():
            a = R.auc_ties(v[P_], v[N_])
            a2 = R.auc_ties(mine[alias[nm]][P_], mine[alias[nm]][N_]) if nm in alias else np.nan
            out["auc"].append([st, nm, ref.get((st, nm)), round(a, 4), round(a2, 4) if np.isfinite(a2) else ""])
    ok = all(r[2] is not None and abs(r[2] - r[3]) < 5e-5 and (r[4] == "" or abs(r[4] - r[3]) < 5e-5) for r in out["auc"])
    log.append(f"R9 AUC s>=0.04 reproduced: {ok} ({len(out['auc'])} values; R9 score code and D1 family code agree)")
    # transfer, R9 definition (threshold at FPR <= 1 % on the source's s >= 0.04 scenes)
    reft = {}
    with open(os.path.join(A.r9, "detect_transfer.csv")) as f:
        for r in csv.DictReader(f):
            reft[(r["calibrated_on"], r["applied_to"], r["score"])] = [float(r[k]) for k in
                                                                      ("tpr_prints_s>=0.04", "fpr_scenes_s>=0.04", "fpr_scenes_0<s<0.04", "fpr_scenes_s=0")]
    sc = {st: R.detection_scores(S[st]) for st in SETS}
    for src, dst in (("oodtum", "oodeth"), ("oodeth", "oodtum")):
        for nm in [k[2] for k in reft if k[0] == src and k[1] == dst]:
            thr = calib_threshold(sc[src][nm], S[src], "large", 0.01)
            Sd, vd = S[dst], sc[dst][nm]
            pr, scn, s = Sd["cls"] == "print", R.is_scene(Sd), Sd["s"]
            got = [float((vd[pr & (s >= 0.04)] >= thr).mean()), float((vd[scn & (s >= 0.04)] >= thr).mean()),
                   float((vd[scn & (s > 0) & (s < 0.04)] >= thr).mean()), float((vd[scn & (s == 0)] >= thr).mean())]
            out["transfer"].append([src, dst, nm] + reft[(src, dst, nm)] + [round(x, 4) for x in got])
    ok_t = all(abs(r[3 + i] - r[7 + i]) < 6e-5 for r in out["transfer"] for i in range(4))
    log.append(f"R9 detect_transfer.csv reproduced: {ok_t} ({len(out['transfer'])} rows)")
    # Table 2 points
    for st_i, st in enumerate(SETS):
        Ts = S[st]; G = gates(Ts); pts = named_points(Ts, G)
        for nm, tab in TABLE2.items():
            m = t2_metrics(Ts, pts[nm][1])
            mine = [m["print3d_small"], m["print3d_large"], m["scene_cost_pooled"],
                    m["scene_cost_worst"] if nm.startswith("RAFT") else m["scene_cost_s0.01"], m["rot_flattened"], m["rot_p3d_drop"]]
            out["table2"].append([nm, st] + [tab[i][st_i] for i in range(5)] + [round(x, 2) for x in mine])
    return out


def calib_threshold(v, Ts, band, f):
    """R9 rule: the lowest threshold whose FPR on the band's scenes is <= f (inf when none); band "pooled" = all s > 0."""
    m = (Ts["s"] > 0) if band == "pooled" else BANDS[band](Ts["s"])
    pos, neg = (Ts["cls"] == "print") & m, R.is_scene(Ts) & m
    c = Curve(v, pos, neg, np.zeros(Ts["n"], int), 1)
    return float(c.at_fpr(np.ones((1, 1)), f)[2][0])


# ----------------------------------------------------------------------------- main analysis

def analyse(S, rot, A, log):
    res = {"matched": [], "matched_tpr": [], "points": [], "transfer": [], "cross": [], "auc": [], "curves": {}, "ceiling": [], "single": []}
    for st in SETS:
        Ts = S[st]; G = gates(Ts)
        scenes = sorted(set(Ts["scene"])); cid = np.array([scenes.index(x) for x in Ts["scene"]]); C = len(scenes)
        W = boot_weights(C, A.boot); W1 = np.ones((1, C))
        s, pr, scn = Ts["s"], Ts["cls"] == "print", R.is_scene(Ts)
        rot0 = scn & (s == 0)
        log.append(f"{st}: {Ts['n']} rows, {C} scene clusters; F9 gate differs from the frozen gate on {int((G['f9'] != G['frozen']).sum())} rows "
                   f"(opened {int((G['f9'] & ~G['frozen']).sum())}, closed {int((~G['f9'] & G['frozen']).sum())})")
        pts = named_points(Ts, G)
        for gname in ("f9", "frozen"):
            fs = family_scores(Ts, G[gname])
            fams = FAMS if gname == "f9" else GATED
            curves = {}
            for band, bf in BANDS.items():
                bm = bf(s); pos, neg = pr & bm, scn & bm
                for fam in fams:
                    curves[(fam, band)] = Curve(fs[fam], pos, neg, cid, C)
                    if gname == "f9":
                        res["auc"].append([st, band, fam, round(R.auc_ties(fs[fam][pos], fs[fam][neg]), 4)])
                        res["ceiling"].append([st, band, fam, int(pos.sum()), int(neg.sum()), float(np.isfinite(fs[fam][pos]).mean()),
                                               float(np.isfinite(fs[fam][neg]).mean())])
                # matched FPR, with paired differences against RBA tau (same draws)
                boot = {}
                for fam in fams:
                    c = curves[(fam, band)]
                    boot[fam] = {f: chunked(lambda w, c=c, f=f: c.at_fpr(w, f), W) for f in FPRS}
                for fam in fams:
                    c = curves[(fam, band)]
                    for f in FPRS:
                        tp, fp, th = c.at_fpr(W1, f)
                        tb = boot[fam][f][0]
                        lo, hi = ci(tb)
                        rf = float((fs[fam][rot0] >= th[0]).mean())
                        rc = rotctrl_rate(rot, gname, fam, th[0])
                        d = boot["RBA tau"][f][0] - tb
                        dlo, dhi = ci(d)
                        tpr_rba = curves[("RBA tau", band)].at_fpr(W1, f)[0][0]
                        res["matched"].append([gname, st, band, fam, f, int((pr & bf(s)).sum()), int((scn & bf(s)).sum()), tp[0], lo, hi, fp[0], th[0],
                                               rf, rc, tpr_rba - tp[0], dlo, dhi])
                # FPR at the frozen rule's print catch (matched TPR), per draw
                fr = pts["RBA-select (frozen rule, F9 gate) = Table 2" if gname == "f9" else "RBA-select, pre-F9 gate (R9)"][1]
                bm = bf(s); pos, neg = pr & bm, scn & bm
                tpr_fr = chunked(lambda w: (w @ np.bincount(cid[pos & fr], minlength=C)) / (w @ np.bincount(cid[pos], minlength=C)), W)
                fpr_fr = chunked(lambda w: (w @ np.bincount(cid[neg & fr], minlength=C)) / (w @ np.bincount(cid[neg], minlength=C)), W)
                t0, f0 = float(fr[pos].mean()), float(fr[neg].mean())
                for fam in fams:
                    c = curves[(fam, band)]
                    fp_pt = c.at_tpr(W1, np.array([t0]))[0]
                    fb = np.concatenate([c.at_tpr(W[i:i + 250], tpr_fr[i:i + 250]) for i in range(0, len(W), 250)])
                    lo, hi = ci(fb); dlo, dhi = ci(fb - fpr_fr)
                    res["matched_tpr"].append([gname, st, band, fam, t0, f0, fp_pt, lo, hi, fp_pt - f0, dlo, dhi, float(np.isnan(fb).mean())])
            # one threshold for every s (as a deployed rule, which does not know s): set at FPR <= f on all s > 0 scenes pooled,
            # read per band; re-picked in every draw; paired differences against RBA tau
            pm = s > 0
            sing = {}
            for fam in fams:
                v = fs[fam]
                u = np.unique(v[(pr | scn) & pm & np.isfinite(v)])[::-1]
                pool = Curve(v, pr & pm, scn & pm, cid, C, u)
                bc = {b: Curve(v, pr & BANDS[b](s), scn & BANDS[b](s), cid, C, u) for b in BANDS}
                sing[fam] = {}
                for f in FPRS:
                    k1 = pool.k_at_fpr(W1, f)
                    kb = np.concatenate([pool.k_at_fpr(W[i:i + 250], f) for i in range(0, len(W), 250)])
                    thr = float(u[k1[0]]) if k1[0] >= 0 else np.inf
                    pt = {b: bc[b].rates_at_k(W1, k1) for b in BANDS}
                    bt = {b: tuple(np.concatenate(x) for x in zip(*[bc[b].rates_at_k(W[i:i + 250], kb[i:i + 250])
                                                                     for i in range(0, len(W), 250)])) for b in BANDS}
                    sing[fam][f] = (thr, pt, bt, pool.rates_at_k(W1, k1))
            for fam in fams:
                for f in FPRS:
                    thr, pt, bt, pp = sing[fam][f]
                    row = [gname, st, fam, f, thr, float(pp[0][0]), float(pp[1][0])]
                    for b in BANDS:
                        rt, rf = sing["RBA tau"][f][2][b]
                        row += [float(pt[b][0][0]), *ci(bt[b][0]), float(pt[b][1][0]), *ci(bt[b][1]),
                                float(sing["RBA tau"][f][1][b][0][0] - pt[b][0][0]), *ci(rt - bt[b][0]),
                                float(sing["RBA tau"][f][1][b][1][0] - pt[b][1][0]), *ci(rf - bt[b][1])]
                    row += [float((fs[fam][rot0] >= thr).mean()), rotctrl_rate(rot, gname, fam, thr)]
                    res["single"].append(row)
            # crossings of the point-estimate curves (TPR at FPR on a grid 0 ... 10 %)
            grid = np.round(np.arange(0, 0.1001, 0.0025), 4)
            for band in BANDS:
                ref = np.array([curves[("RBA tau", band)].at_fpr(W1, f)[0][0] for f in grid])
                for fam in fams:
                    if fam == "RBA tau":
                        continue
                    o = np.array([curves[(fam, band)].at_fpr(W1, f)[0][0] for f in grid])
                    res["cross"].append([gname, st, band, fam, sign_pattern(grid, ref - o)])
            res["curves"][(gname, st)] = curve_table(Ts, fs, fams, rot0, s, pr, scn)
        # named points with CIs (decision view) and Table 2 metrics
        for nm, (fam, fl) in pts.items():
            row = [st, nm]
            for band, bf in BANDS.items():
                bm = bf(s)
                row += list(mean_ci(Ts["scene"], pr & bm, fl, A.boot)) + list(mean_ci(Ts["scene"], scn & bm, fl, A.boot))
            row += [float(fl[rot0].mean()), int(fl[rot0].sum()), int(rot0.sum())]
            m = t2_metrics(Ts, fl)
            row += [m["print3d_small"], m["print3d_large"], m["scene_cost_pooled"], m["scene_cost_s0.01"], m["scene_cost_worst"], m["rot_p3d_drop"]]
            res["points"].append(row)
    # transfer test: threshold at FPR <= 1 % on the source, applied to the target
    for gname in ("f9", "frozen"):
        for src, dst in (("oodtum", "oodeth"), ("oodeth", "oodtum")):
            Ss, Sd = S[src], S[dst]
            fss, fsd = family_scores(Ss, gates(Ss)[gname]), family_scores(Sd, gates(Sd)[gname])
            for mode in ("large", "pooled", "band"):
                for fam in (FAMS if gname == "f9" else GATED):
                    for band in ("small", "large", "s0.01"):
                        cal = band if mode == "band" else mode
                        if mode == "band" and band == "s0.01":
                            continue
                        thr = calib_threshold(fss[fam], Ss, cal, 0.01)
                        fl = fsd[fam] >= thr
                        res["transfer"].append(transfer_row(gname, src, dst, mode, cal, fam, band, thr, fl, Sd, rot, A))
            # the frozen rule itself (no calibration) on the target, for reference
            if gname == "f9":
                fl = R.flat_final(Sd, g=gates(Sd)["f9"])
                for band in ("small", "large", "s0.01"):
                    res["transfer"].append(transfer_row(gname, src, dst, "frozen rule", "-", "RBA-select (frozen, tau 5000)", band, 5000.0, fl, Sd,
                                                        rot, A, rot_flat=rotctrl_frozen(rot)))
    return res


def transfer_row(gname, src, dst, mode, cal, fam, band, thr, fl, Sd, rot, A, rot_flat=None):
    s, pr, scn = Sd["s"], Sd["cls"] == "print", R.is_scene(Sd)
    bm = BANDS[band](s)
    t = mean_ci(Sd["scene"], pr & bm, fl, A.boot); f = mean_ci(Sd["scene"], scn & bm, fl, A.boot)
    r0 = scn & (s == 0)
    rc = rotctrl_rate(rot, gname, fam, thr) if rot_flat is None else rot_flat
    return [gname, src, dst, mode, cal, fam, band, thr, *t, *f, float(fl[r0].mean()), int(fl[r0].sum()), int(r0.sum()), rc]


_ROT = {}


def rotctrl_rate(rot, gname, fam, thr):
    """Share of the rendered rotation-only scene twins (f1_rotctrl) a family flattens at threshold thr (NaN: no statistic there)."""
    if rot is None:
        return np.nan
    key = (gname, fam)
    if key not in _ROT:
        G = gates(rot) if gname == "frozen" else {"f9": gate_f9(rot, 0.0)[0]}
        _ROT[key] = family_scores(rot, G[gname])[fam]
    v = _ROT[key]; sc = rot["cls"] == "scene"
    if fam.startswith("SIFT"):
        return np.nan
    return float((v[sc] >= thr).mean())


def rotctrl_frozen(rot):
    if rot is None:
        return np.nan
    fl = R.flat_final(rot, g=gate_f9(rot, 0.0)[0])
    return float(fl[rot["cls"] == "scene"].mean())


def curve_table(Ts, fs, fams, rot0, s, pr, scn):
    """Per family: every distinct finite threshold with TPR / FPR in each band and the rotation-only flattening."""
    out = {}
    for fam in fams:
        v = fs[fam]
        u = np.unique(v[np.isfinite(v)])[::-1]
        cols = {}
        for band, bf in BANDS.items():
            bm = bf(s)
            for nm, m in (("tpr", pr & bm), ("fpr", scn & bm)):
                x = np.sort(v[m])[::-1]                     # descending
                cols[f"{nm}_{band}"] = np.searchsorted(-x, -u, side="right") / max(m.sum(), 1)
        x = np.sort(v[rot0])[::-1]
        cols["rot_s0"] = np.searchsorted(-x, -u, side="right") / max(rot0.sum(), 1)
        out[fam] = (u, cols)
    return out


def sign_pattern(grid, d, tol=0.005):
    """Compress the sign of RBA - family over the FPR grid: '+' RBA higher by > tol, '-' lower, '=' within tol."""
    sym = np.where(d > tol, "+", np.where(d < -tol, "-", "="))
    segs, start = [], 0
    for i in range(1, len(sym) + 1):
        if i == len(sym) or sym[i] != sym[start]:
            segs.append(f"{sym[start]}[{100 * grid[start]:.2f}-{100 * grid[i - 1]:.2f}%]")
            start = i
    return " ".join(segs)


# ----------------------------------------------------------------------------- figures

COL = {"RBA": "#2a78d6", "SIFT": "#eb6834", "RAFT": "#1baf7a"}
STYLE = {"RBA tau": (COL["RBA"], "-", 2.0), "RBA lam_max": (COL["RBA"], (0, (4, 2)), 1.6), "SIFT + gate": (COL["SIFT"], "-", 2.0),
         "RAFT + gate": (COL["RAFT"], "-", 2.0), "SIFT": (COL["SIFT"], (0, (1, 1.5)), 1.6), "RAFT H": (COL["RAFT"], (0, (1, 1.5)), 1.6)}
LABEL = {"RBA tau": "RBA-select, τ swept", "RBA lam_max": "RBA-select, λ_max swept", "SIFT + gate": "SIFT plane test + our gate",
         "RAFT + gate": "RAFT plane test + our gate", "SIFT": "SIFT plane test, ungated (flattens rotations)",
         "RAFT H": "RAFT homography inliers, ungated (flattens rotations)"}
MARK = {"RBA-select (frozen rule, F9 gate) = Table 2": ("RBA tau", "*", 13, "frozen rule (τ 5000, λ_max 0.3)"),
        "SIFT + gate, tc 0.1, F9 gate": ("SIFT + gate", "o", 7, "Table 2 threshold"),
        "RAFT + gate, tc 0.01, F9 gate": ("RAFT + gate", "s", 7, "Table 2 threshold"),
        "SIFT, tc 0.1 = Table 2": ("SIFT", "D", 6, "Table 2 threshold"),
        "RAFT + gate, dev pick on the full sweep, F9 gate": ("RAFT + gate", "s", 7, "dev pick, full sweep")}


def figures(S, res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                         "ytick.color": "#52514e", "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    pts = {(r[0], r[1]): r for r in res["points"]}
    bidx = {"small": 0, "large": 1, "s0.01": 2}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharey=True)
    for i, st in enumerate(SETS):
        cur = res["curves"][("f9", st)]
        for j, band in enumerate(BANDS):
            ax = axes[i, j]
            for f in FPRS:
                ax.axvline(100 * f, color="#d6d5d0", lw=0.8, zorder=0)
            for fam in FAMS:
                u, cols = cur[fam]
                x = np.r_[0, cols[f"fpr_{band}"]] * 100; y = np.r_[0, cols[f"tpr_{band}"]] * 100
                c, ls, lw = STYLE[fam]
                ax.step(x, y, where="post", color=c, ls=ls, lw=lw, label=LABEL[fam], zorder=2)
            for nm, (fam, mk, ms, _) in MARK.items():
                r = pts[(st, nm)]; k = 2 + 6 * bidx[band]
                tpr, fpr = r[k], r[k + 3]
                c = STYLE[fam][0]
                face = "white" if (fam == "SIFT" or "dev pick" in nm) else c
                ax.plot(100 * fpr, 100 * tpr, mk, ms=ms, mfc=face, mec="white" if face != "white" else c, mew=1.2 if face != "white" else 1.5,
                        zorder=4, clip_on=False)
            ax.set_xlim(0, 2 if band == "large" else 10); ax.set_ylim(0, 100)
            ax.set_title(f"{SNAME[st]}, {BLAB[band]}" + (" (FPR axis 0-2 %)" if band == "large" else ""), fontsize=10, color="#0b0b0b", loc="left")
            if i == 1:
                ax.set_xlabel("real scenes flattened, FPR (%)")
            if j == 0:
                ax.set_ylabel("prints flattened, TPR (%)")
            ax.grid(axis="y", color="#ecebe8", lw=0.6)
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], marker="*", ls="", ms=12, mfc=COL["RBA"], mec="white"),
          Line2D([], [], marker="o", ls="", ms=7, mfc=COL["SIFT"], mec="white"),
          Line2D([], [], marker="s", ls="", ms=7, mfc=COL["RAFT"], mec="white"),
          Line2D([], [], marker="D", ls="", ms=6, mfc="white", mec=COL["SIFT"], mew=1.5),
          Line2D([], [], marker="s", ls="", ms=7, mfc="white", mec=COL["RAFT"], mew=1.5)]
    l += ["frozen RBA-select (τ 5000, λ_max 0.3)", "SIFT + gate at Table 2's tc 0.1", "RAFT + gate at Table 2's tc 0.01", "SIFT at Table 2's tc 0.1",
          f"RAFT + gate, dev pick on the full sweep (tc {-RAFT_DEV['thr']:.3f})"]
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("D1: prints caught vs real scenes lost (VGGT, OOD v2 test; gated families use the F9 gate; vertical lines: FPR 0.5 / 1 / 2 / 5 %)",
                 fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"d1_curves.{ext}"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    # full-range version (FPR 0-100 %), same layout
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), sharey=True)
    for i, st in enumerate(SETS):
        cur = res["curves"][("f9", st)]
        for j, band in enumerate(BANDS):
            ax = axes[i, j]
            for fam in FAMS:
                u, cols = cur[fam]
                c, ls, lw = STYLE[fam]
                ax.step(np.r_[0, cols[f"fpr_{band}"]] * 100, np.r_[0, cols[f"tpr_{band}"]] * 100, where="post", color=c, ls=ls, lw=lw,
                        label=LABEL[fam])
            ax.set_xscale("symlog", linthresh=1); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
            ax.set_title(f"{SNAME[st]}, {BLAB[band]}", fontsize=10, loc="left")
            if i == 1:
                ax.set_xlabel("real scenes flattened, FPR (%; linear to 1, log above)")
            if j == 0:
                ax.set_ylabel("prints flattened, TPR (%)")
            ax.grid(axis="y", color="#ecebe8", lw=0.6)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle("D1, full range", fontsize=10.5, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"d1_curves_fullrange.{ext}"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    # rotation-only flattening along the curves vs print catch at s >= 0.04
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for i, st in enumerate(SETS):
        ax = axes[i]; cur = res["curves"][("f9", st)]
        for fam in FAMS:
            u, cols = cur[fam]
            c, ls, lw = STYLE[fam]
            ax.step(np.r_[0, cols["tpr_large"]] * 100, np.r_[0, cols["rot_s0"]] * 100, where="post", color=c, ls=ls, lw=lw, label=LABEL[fam])
        for nm, (fam, mk, ms, _) in MARK.items():
            r = pts[(st, nm)]
            c = STYLE[fam][0]; face = "white" if (fam == "SIFT" or "dev pick" in nm) else c
            ax.plot(100 * r[2 + 6], 100 * r[20], mk, ms=ms, mfc=face, mec="white" if face != "white" else c, mew=1.2, zorder=4, clip_on=False)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_title(f"{SNAME[st]}: rotation-only real scenes (s = 0) flattened", fontsize=10, loc="left")
        ax.set_xlabel("prints flattened at s ≥ 0.04, TPR (%)")
        if i == 0:
            ax.set_ylabel("rotation-only scenes flattened (%)")
        ax.grid(axis="y", color="#ecebe8", lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"d1_rotation.{ext}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------- outputs

def dominance(res):
    """Against the frozen rule's point (F9 gate) on the same set, over each family's whole threshold sweep (test labels, optimistic):
    (a) thresholds that are at least as good on all four counts (TPR small and large >=, FPR small and large <=), and also on the
    rotation-only count; (b) the most permissive threshold whose scene loss is <= the frozen rule's in both bands: its print catch;
    (c) the least permissive threshold that catches >= the frozen rule's large-s prints: its small-s cost."""
    rows = []
    for st in SETS:
        p = next(r for r in res["points"] if r[0] == st and r[1].startswith("RBA-select (frozen rule"))
        ref = {"tpr_small": p[2], "fpr_small": p[5], "tpr_large": p[8], "fpr_large": p[11], "tpr_s0.01": p[14], "fpr_s0.01": p[17], "rot_s0": p[20]}
        for gname in ("f9", "frozen"):
            for fam, (u, cols) in res["curves"][(gname, st)].items():
                c = {k: np.asarray(v) for k, v in cols.items()}
                ge = (c["tpr_small"] >= ref["tpr_small"] - 1e-12) & (c["tpr_large"] >= ref["tpr_large"] - 1e-12)
                le = (c["fpr_small"] <= ref["fpr_small"] + 1e-12) & (c["fpr_large"] <= ref["fpr_large"] + 1e-12)
                dom = ge & le; dom_r = dom & (c["rot_s0"] <= ref["rot_s0"] + 1e-12)
                ib = np.nonzero(le)[0]; b = ib[-1] if len(ib) else None
                ic = np.nonzero(c["tpr_large"] >= ref["tpr_large"] - 1e-12)[0]; cc = ic[0] if len(ic) else None
                pick = lambda i: ([float(u[i])] + [float(c[k][i]) for k in ("tpr_small", "fpr_small", "tpr_large", "fpr_large", "fpr_s0.01", "rot_s0")]
                                  if i is not None else [np.nan] * 7)
                rows.append([gname, st, fam, len(u), int(dom.sum()), int(dom_r.sum())] + pick(b) + pick(cc))
    return rows


def criterion_sweep(Ts, v):
    """Every distinct finite threshold of score v on table Ts, in Table 2's units: house criterion pass flag, print P(3D) small / large,
    scene P(3D) drop pooled s > 0, at s = 0.01, worst level (>= 30 scenes), rotation-only (s = 0) flattened share and P(3D) drop."""
    s, pr, scn, b3 = Ts["s"], Ts["cls"] == "print", R.is_scene(Ts), Ts["q"] > 0.5
    levels = [x for x in sorted(set(s)) if x > 0]
    u = np.unique(v[np.isfinite(v)])[::-1]

    def n_ge(m):                                         # rows of m flattened at each threshold
        x = np.sort(v[m])[::-1]
        return np.searchsorted(-x, -u, side="right")
    n_sc = {x: int((scn & (s == x)).sum()) for x in levels}
    drop = {x: n_ge(scn & b3 & (s == x)) / max(n_sc[x], 1) for x in levels}
    pooled = sum(drop[x] * n_sc[x] for x in levels) / sum(n_sc.values())
    worst = np.max([drop[x] for x in levels if n_sc[x] >= 30], axis=0)
    hi, lo, r0 = pr & (s >= 0.04), pr & (s > 0) & (s < 0.04), scn & (s == 0)
    return {"u": u, "ok": (pooled <= 0.02 + 1e-12) & (worst <= 0.05 + 1e-12),
            "p3_lo": (b3[lo].sum() - n_ge(lo & b3)) / lo.sum(), "p3_hi": (b3[hi].sum() - n_ge(hi & b3)) / hi.sum(),
            "pooled": pooled, "s001": drop[0.01], "worst": worst, "rot_flat": n_ge(r0) / r0.sum(), "rot_drop": n_ge(r0 & b3) / r0.sum()}


def criterion_pick(sw):
    """House rule: among thresholds passing the scene criterion, the fewest prints 3D at s >= 0.04 (inf: none passes)."""
    if not sw["ok"].any():
        return np.inf
    return float(sw["u"][np.nonzero(sw["ok"])[0][np.argmin(sw["p3_hi"][sw["ok"]])]])


def criterion_apply(sw, thr):
    """Table 2 metrics (%, pp) of the sweep at threshold thr (inf: nothing flattened)."""
    k = np.nonzero(sw["u"] >= thr)[0]
    if not np.isfinite(thr) or len(k) == 0:
        return [np.nan] * 8
    i = k[-1]
    return [100 * float(sw[c][i]) for c in ("p3_lo", "p3_hi", "pooled", "s001", "worst", "rot_flat", "rot_drop")] + [int(sw["ok"][i])]


def criterion_best(S, D):
    """The house scene criterion (LOG 23 Oct 01:15: scene P(3D) drop <= 0.02 pooled over s > 0 and <= 0.05 at every level with >= 30
    scenes) over each family's full threshold sweep, three ways: picked on the same test set (optimistic), picked on ooddev (the paper's
    protocol, but on the full sweep instead of a grid), picked on the other test set (transfer). Table 2's units."""
    rows = []
    sw = {}
    for st, Ts in list(S.items()) + [("ooddev", D)]:
        G = gates(Ts)
        for gname in ("f9", "frozen"):
            fs = family_scores(Ts, G[gname])
            for fam in (FAMS if gname == "f9" else GATED):
                sw[(st, gname, fam)] = criterion_sweep(Ts, fs[fam])
    other = {"oodtum": "oodeth", "oodeth": "oodtum"}
    for st in SETS:
        for gname in ("f9", "frozen"):
            for fam in (FAMS if gname == "f9" else GATED):
                for src in (st, "ooddev", other[st]):
                    thr = criterion_pick(sw[(src, gname, fam)])
                    how = "same test set (optimistic)" if src == st else ("dev (full sweep)" if src == "ooddev" else f"other test set ({SNAME[src]})")
                    rows.append([gname, st, fam, how, thr] + criterion_apply(sw[(st, gname, fam)], thr))
    return rows


def save(res, rep, out):
    write_csv(f"{out}/d1_criterion_best.csv", ["gate", "set", "family", "threshold_picked_on", "threshold", "print3d_small_pct",
                                               "print3d_large_pct", "scene_cost_pooled_pp", "scene_cost_s0.01_pp", "scene_cost_worst_pp",
                                               "rot_s0_flattened_pct", "rot_s0_p3d_drop_pp", "passes_criterion_on_this_set"], res["criterion"])
    write_csv(f"{out}/d1_dominance.csv", ["gate", "set", "family", "n_thresholds", "n_dominating_4_counts", "n_dominating_with_rotations",
                                          "b_threshold", "b_tpr_small", "b_fpr_small", "b_tpr_large", "b_fpr_large", "b_fpr_s0.01", "b_rot_s0",
                                          "c_threshold", "c_tpr_small", "c_fpr_small", "c_tpr_large", "c_fpr_large", "c_fpr_s0.01", "c_rot_s0"],
              dominance(res))
    write_csv(f"{out}/d1_matched_fpr.csv", ["gate", "set", "band", "family", "target_fpr", "n_print", "n_scene", "tpr", "tpr_lo", "tpr_hi",
                                            "fpr_achieved", "threshold", "rot_s0_flattened", "rotctrl_flattened", "rba_tau_minus_this",
                                            "diff_lo", "diff_hi"], res["matched"])
    write_csv(f"{out}/d1_matched_tpr.csv", ["gate", "set", "band", "family", "frozen_rule_tpr", "frozen_rule_fpr", "fpr_at_frozen_tpr", "fpr_lo",
                                            "fpr_hi", "this_minus_frozen_fpr", "diff_lo", "diff_hi", "share_draws_unreachable"], res["matched_tpr"])
    hdr = ["set", "point"]
    for band in BANDS:
        hdr += [f"tpr_{band}", f"tpr_{band}_lo", f"tpr_{band}_hi", f"fpr_{band}", f"fpr_{band}_lo", f"fpr_{band}_hi"]
    hdr += ["rot_s0_flattened", "rot_s0_n_flat", "rot_s0_n", "t2_print3d_small_pct", "t2_print3d_large_pct", "t2_scene_cost_pooled_pp",
            "t2_scene_cost_s0.01_pp", "t2_scene_cost_worst_pp", "t2_rot_p3d_drop_pp"]
    write_csv(f"{out}/d1_points.csv", hdr, res["points"])
    write_csv(f"{out}/d1_transfer.csv", ["gate", "calibrated_on", "applied_to", "calibration", "calibration_band", "family", "band", "threshold",
                                         "tpr", "tpr_lo", "tpr_hi", "fpr", "fpr_lo", "fpr_hi", "rot_s0_flattened", "rot_s0_n_flat", "rot_s0_n",
                                         "rotctrl_flattened"], res["transfer"])
    hdr = ["gate", "set", "family", "target_fpr_pooled_s>0", "threshold", "tpr_pooled", "fpr_pooled"]
    for b in BANDS:
        hdr += [f"tpr_{b}", f"tpr_{b}_lo", f"tpr_{b}_hi", f"fpr_{b}", f"fpr_{b}_lo", f"fpr_{b}_hi", f"rba_minus_this_tpr_{b}", "lo", "hi",
                f"rba_minus_this_fpr_{b}", "lo", "hi"]
    write_csv(f"{out}/d1_single_threshold.csv", hdr + ["rot_s0_flattened", "rotctrl_flattened"], res["single"])
    write_csv(f"{out}/d1_crossing.csv", ["gate", "set", "band", "family", "rba_tau_minus_family_over_fpr_0_10pct"], res["cross"])
    write_csv(f"{out}/d1_auc.csv", ["set", "band", "family", "auc_ties_half"], res["auc"])
    write_csv(f"{out}/d1_ceiling.csv", ["set", "band", "family", "n_print", "n_scene", "share_prints_with_a_score", "share_scenes_with_a_score"],
              res["ceiling"])
    for (gname, st), cur in res["curves"].items():
        rows = []
        for fam, (u, cols) in cur.items():
            for i in range(len(u)):
                rows.append([fam, float(u[i])] + [float(cols[k][i]) for k in cols])
        keys = list(next(iter(cur.values()))[1].keys())
        write_csv(f"{out}/d1_curve_{gname}_{st}.csv", ["family", "threshold"] + keys, rows)
    write_csv(f"{out}/d1_repro_auc.csv", ["set", "score", "r9_auc", "recomputed_r9_code", "recomputed_d1_family"], rep["auc"])
    write_csv(f"{out}/d1_repro_transfer.csv", ["calibrated_on", "applied_to", "score", "r9_tpr_s>=0.04", "r9_fpr_s>=0.04", "r9_fpr_0<s<0.04",
                                               "r9_fpr_s=0", "d1_tpr_s>=0.04", "d1_fpr_s>=0.04", "d1_fpr_0<s<0.04", "d1_fpr_s=0"], rep["transfer"])
    write_csv(f"{out}/d1_repro_table2.csv", ["point", "set", "t2_print3d_small", "t2_print3d_large", "t2_scene_cost_pooled", "t2_scene_cost_s0.01_or_worst",
                                             "t2_rotations", "d1_print3d_small", "d1_print3d_large", "d1_scene_cost_pooled", "d1_scene_cost_s0.01_or_worst",
                                             "d1_rot_flattened_pct", "d1_rot_p3d_drop_pp"], rep["table2"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=f"{ROOT}/ops/reports/scratch_results/rigor")
    ap.add_argument("--cams", default=f"{ROOT}/ops/reports/F9_data/f9_cams_test.npz")
    ap.add_argument("--cams_dev", default=f"{ROOT}/ops/reports/F9_data/f9_cams_dev.npz")
    ap.add_argument("--rotctrl", default=f"{ROOT}/ops/reports/F9_data/rotctrl_vggt.npz")
    ap.add_argument("--r9", default=f"{ROOT}/ops/reports/R9_data")
    ap.add_argument("--out", default=f"{ROOT}/ops/reports/D1_data")
    ap.add_argument("--boot", type=int, default=2000)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    warnings.simplefilter("ignore", RuntimeWarning)
    S = load(A)
    rot = load_rotctrl(A.rotctrl, A.cams) if os.path.exists(A.rotctrl) else None
    log = []
    rep = reproduce(S, A, log)
    for r in rep["table2"]:
        log.append("Table 2 point " + " | ".join(str(x) for x in r))
    D = add_cams(R.load_table(f"{A.data}/tables/dev_vggt.npz", f"{A.data}/base/report_dev_v3_vggt.json", dev=True), A.cams_dev)
    assert D["cams_missing"] == 0, D["cams_missing"]
    RAFT_DEV["thr"] = criterion_pick(criterion_sweep(D, family_scores(D, gates(D)["f9"])["RAFT + gate"]))
    log.append(f"RAFT + gate, house criterion on ooddev over the full sweep (F9 gate): flat when off-plane fraction <= {-RAFT_DEV['thr']:.5f}")
    res = analyse(S, rot, A, log)
    res["criterion"] = criterion_best(S, D)
    save(res, rep, A.out)
    figures(S, res, A.out)
    with open(f"{A.out}/d1_log.txt", "w") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
