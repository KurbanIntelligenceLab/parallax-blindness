"""N3a: parallax-blindness score (PBS), a calibrated continuous score next to the final pipeline's flatten decision.

Pre-registered in ops/LOG.md (28 Oct 15:43, [N3a][PRE-REG]). The decision itself is unchanged (frozen rule + K2). The score is
built only from the quantities that decision reads, taken from the decision-free fields (rigor tables / fit-check rows):
  K2 outcome (f9_fitcheck.gate_f9(T, 0, "min2nf")): open / poor_fit / no_evidence
  open        -> PBS = sigmoid(b + w . x), x from
                 x1 = asinh(LR0 / tau)              deviance margin of the plane over the model relief (tau = 5000)
                 x2 = asinh((LR0 - LR-1) / tau)     plane over the flipped relief
                 x3 = max 3x3 region gain - 0.3     regions with >= 100 points; NaN (no such region) -> 1 - 0.3
  poor_fit, no_evidence -> 0.5 (equal odds: the rule abstains; amended 28 Oct 15:45 before test. The pre-registered constants,
                 the class-balanced print shares of dev windows with that outcome, are still fitted and reported: c_noev = 0.83
                 would call every pure rotation print-like, which only reflects the twin design)
The logistic is hybrid_eval.fit_logistic (standardised features, L2 C = 1, class-balanced), fitted on ooddev K2-open windows
with s > 0 (prints = 1, scenes with GT relief >= 0.02 = 0), so PBS is a probability at equal prior odds; a deployment prior pi
adds log(pi / (1 - pi)) to the logit. The feature set is picked on dev by 5-fold scene-grouped CV log-loss.

Usage (python n3_score.py ...):
  dev    --data DIR --cams_dev F --out model.json        fit + CV pick + dev reliability (also the soft-output dev check)
  test   --data DIR --cams_test F --model model.json --out test.json [--conf conf.npz]   read once
  real   --fc DIR --model model.json --out real.json [--rows name=result.json:key:labelfield ...]   real sets, ranking
DIR is laid out as for hybrid_eval.py (tables/dev_vggt.npz, tables/test_vggt.npz, base/report_*_vggt.json)."""
import argparse, gzip, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rigor_tables import load_table, sub, rmax_of, flat_final, TAU, LAM_MAX
from f9_fitcheck import add_cams, gate_f9, table_from_fc, load_fc
from hybrid_eval import fit_logistic, masks, evaluate
from ood_scenes import ood_scene

FEATS = {"a": [0], "b": [0, 2], "c": [0, 1, 2]}
ABSTAIN = 0.5                     # amended 28 Oct 15:45 (before test): K2 abstains -> equal odds (c_poor / c_noev leak the twin design)
N_BOOT, N_BINS = 1000, 10


# ----------------------------------------------------------------------------------------------------------------------
def raw_features(T):
    rm = rmax_of(T)
    with np.errstate(invalid="ignore"):
        x1 = np.arcsinh(T["lr0"] / TAU)
        x2 = np.arcsinh((T["lr0"] - T["lrm"]) / TAU)
    x3 = np.where(np.isfinite(rm), rm, 1.0) - LAM_MAX
    return np.nan_to_num(np.c_[x1, x2, x3], nan=0.0, posinf=50.0, neginf=-50.0)


def k2(T):
    return gate_f9(T, 0.0, "min2nf")


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def pbs(T, M):
    """The score for every row of a table (needs info / hyp / regions; and focal / cam_rot for K2)."""
    _, oc = k2(T)
    cols = FEATS[M["feats"]]
    X = raw_features(T)[:, cols]
    p = sigmoid(((X - np.array(M["mu"])) / np.array(M["sd"])) @ np.array(M["w"]) + M["b"])
    return np.where(oc == "open", p, ABSTAIN), oc


# ----------------------------------------------------------------------------------------------------------------------
def logloss(p, y, wt):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(wt * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / wt.sum())


def bal_weights(y):
    n = len(y)
    return np.where(y == 1, n / (2.0 * max(y.sum(), 1)), n / (2.0 * max((1 - y).sum(), 1)))


def train_rows(T):
    pr, sc = masks(T)
    _, oc = k2(T)
    m = (T["s"] > 0) & (pr | sc)
    return m, oc, pr.astype(float)


def fit_model(T, feats):
    m, oc, y = train_rows(T)
    mo = m & (oc == "open")
    mu, sd, w, b = fit_logistic(raw_features(T)[mo][:, FEATS[feats]], y[mo])
    c = {}
    for k in ("poor_fit", "no_evidence"):
        mk = m & (oc == k)
        c[k] = balanced_share_y(y[mk], y[m])
    return dict(feats=feats, mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), b=float(b), c_poor=c["poor_fit"], c_noev=c["no_evidence"],
                n_open=int(mo.sum()), n_poor=int((m & (oc == "poor_fit")).sum()), n_noev=int((m & (oc == "no_evidence")).sum()))


def balanced_share_y(yk, yall):
    """Class-balanced print share within a subset: the share each class has of its own total, weighted to equal prior odds,
    i.e. P(print | subset) when P(print) = 1/2 in the training population."""
    n1, n0 = max((yall == 1).sum(), 1), max((yall == 0).sum(), 1)
    a, b = (yk == 1).sum() / n1, (yk == 0).sum() / n0
    return float(a / (a + b)) if a + b > 0 else 0.5


def grouped_folds(T, m, k=5, seed=0):
    sc = np.array(sorted(set(T["scene"][m])))
    rng = np.random.default_rng(seed); rng.shuffle(sc)
    fold_of = {s: i % k for i, s in enumerate(sc)}
    return np.array([fold_of.get(s, -1) for s in T["scene"]])


def cv_logloss(T, feats, k=5):
    m, oc, y = train_rows(T)
    f = grouped_folds(T, m, k)
    P = np.full(T["n"], np.nan)
    for i in range(k):
        tr, te = m & (f != i), m & (f == i)
        M = fit_model(sub(T, tr), feats)
        P[te] = pbs(sub(T, te), M)[0]
    return logloss(P[m], y[m], bal_weights(y[m])), P


# ----------------------------------------------------------------------------------------------------------------------
def auc(pos, neg):
    from scipy.stats import rankdata
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ap(score, y):
    """Average precision (prints positive), ties broken pessimistically-free by sklearn's step definition."""
    o = np.argsort(-score, kind="mergesort"); s, yy = score[o], y[o]
    # group ties: precision evaluated at the end of each tie block
    tp = np.cumsum(yy); fp = np.cumsum(1 - yy)
    last = np.r_[s[1:] != s[:-1], True]
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp); rec = tp / max(yy.sum(), 1)
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def boot_rank(T, m, scores, y, B=N_BOOT, seed=0):
    """AUROC / AP with a scene-cluster bootstrap (rows m)."""
    cl = T["scene"][m]; us = sorted(set(cl)); idx = {c: i for i, c in enumerate(us)}
    cid = np.array([idx[c] for c in cl]); rows_of = [np.nonzero(cid == i)[0] for i in range(len(us))]
    rng = np.random.default_rng(seed); draws = rng.integers(0, len(us), size=(B, len(us)))
    out = {}
    for nm, v in scores.items():
        v, yy = v[m], y[m]
        a0, p0 = auc(v[yy == 1], v[yy == 0]), ap(v, yy)
        A, P = [], []
        for d in draws:
            ii = np.concatenate([rows_of[j] for j in d])
            A.append(auc(v[ii][yy[ii] == 1], v[ii][yy[ii] == 0])); P.append(ap(v[ii], yy[ii]))
        out[nm] = dict(auroc=a0, auroc_ci=[float(x) for x in np.nanpercentile(A, [2.5, 97.5])],
                       ap=p0, ap_ci=[float(x) for x in np.nanpercentile(P, [2.5, 97.5])], prevalence=float(yy.mean()))
    return out


def reliability(p, y, wt=None, bins=N_BINS):
    """Equal-width bins; with class-balanced weights (equal prior odds) the observed print share is reweighted the same way."""
    wt = np.ones(len(p)) if wt is None else wt
    e = np.linspace(0, 1, bins + 1); k = np.clip(np.digitize(p, e[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for i in range(bins):
        mm = k == i
        if not mm.any():
            continue
        W = wt[mm].sum()
        conf, obs = float((wt[mm] * p[mm]).sum() / W), float((wt[mm] * y[mm]).sum() / W)
        rows.append(dict(bin=[float(e[i]), float(e[i + 1])], n=int(mm.sum()), mean_p=conf, obs=obs))
        ece += W / wt.sum() * abs(conf - obs)
    brier = float((wt * (p - y) ** 2).sum() / wt.sum())
    return dict(bins=rows, ece=float(ece), brier=brier)


def platt(v_dev, y_dev):
    """1-D balanced logistic for a comparator score (higher = print-like); returns a function."""
    ok = np.isfinite(v_dev)
    mu, sd, w, b = fit_logistic(v_dev[ok, None], y_dev[ok])
    fill = float(np.min(v_dev[ok]))                                 # "no value" = the least print-like observed value
    return lambda v: sigmoid(((np.where(np.isfinite(v), v, fill)[:, None] - mu) / sd) @ w + b), dict(mu=mu.tolist(), sd=sd.tolist(), w=w.tolist(), b=float(b), fill=fill)


def comparators(T, conf=None):
    """Comparator scores (higher = more print-like); NaN = not available. Same definitions as rigor_tables.detection_scores."""
    rotk = T["info"][:, :, 1]
    kk = np.argmax(np.where(np.isfinite(rotk), rotk, -np.inf), axis=1)
    cs = T["cls_stats"][np.arange(T["n"]), kk]
    g = gate_f9(T, 0.0, "min2nf")[0]
    ninf = -np.inf
    out = {"classical: RAFT homography inlier ratio": np.where(np.isfinite(cs[:, 0]), cs[:, 0], ninf),
           "classical: RAFT off-plane fraction + our gate (-)": np.where(g & np.isfinite(cs[:, 5]), -cs[:, 5], ninf),
           "base relief ratio q (-)": -T["q"]}
    if conf is not None:
        out["model confidence (-)"] = -conf
    return out


def join_conf(T, path):
    if not path or not os.path.exists(path):
        return None
    Z = np.load(path)
    d = {str(f): float(c) for f, c in zip(Z["fname"], Z["conf"])}
    v = np.array([d.get(str(f), np.nan) for f in T["fname"]])
    print(f"[conf] joined {int(np.isfinite(v).sum())} / {T['n']}")
    return v


# ----------------------------------------------------------------------------------------------------------------------
def load(a, which):
    if which == "dev":
        return add_cams(load_table(f"{a.data}/tables/dev_vggt.npz", f"{a.data}/base/report_dev_v3_vggt.json", dev=True), a.cams_dev)
    return add_cams(load_table(f"{a.data}/tables/test_vggt.npz", f"{a.data}/base/report_v3_vggt.json"), a.cams_test)


def bands(s, pr, sc):
    """Row masks per band (prints vs scenes with GT relief >= 0.02); the last band adds pure-rotation scenes as negatives."""
    return [("0<s<0.04", (s > 0) & (s < 0.04) & (pr | sc)), ("s>=0.04", (s >= 0.04) & (pr | sc)), ("s>0", (s > 0) & (pr | sc)),
            ("0<s<0.04 + s=0 scenes", ((s > 0) & (s < 0.04) & pr) | ((s < 0.04) & sc))]


def soft_q(T):
    g = k2(T)[0]; rm = rmax_of(T)
    return np.where(g & np.isfinite(rm), T["q"] * np.clip(np.nan_to_num(rm, nan=1.0), 0, 1), T["q"])


def relief_err(T, q, m):
    tgt = np.where(T["cls"] == "print", 0.0, 1.0)
    return float(np.minimum(np.abs(q[m] - tgt[m]), 2).mean())


def cmd_dev(a):
    T = load(a, "dev")
    assert T["cams_missing"] == 0
    conf = join_conf(T, a.conf)
    print(f"[dev] rows {T['n']}")
    cv = {f: cv_logloss(T, f)[0] for f in FEATS}
    best = min(cv.values())
    order = sorted(FEATS, key=lambda f: len(FEATS[f]))
    pick = next(f for f in order if cv[f] <= best + 0.005)
    print(f"[dev] CV log-loss (balanced) {cv} -> pick {pick} {FEATS[pick]}")
    M = fit_model(T, pick)
    M["cv_logloss"] = cv
    p, oc = pbs(T, M)
    _, P_cv = cv_logloss(T, pick)
    pr, sc = masks(T); y = pr.astype(float); s = T["s"]
    flat = flat_final(T, g=k2(T)[0])
    out = dict(model=M, dev={})
    for band, m in bands(s, pr, sc):
        comp = comparators(T, conf)
        r = boot_rank(T, m, {"PBS": p, "PBS (5-fold CV)": np.where(np.isfinite(P_cv), P_cv, p), **comp}, y, B=200)
        out["dev"][band] = dict(rank=r, reliability_fit=reliability(p[m], y[m], bal_weights(y[m])),
                                reliability_cv=reliability(P_cv[m], y[m], bal_weights(y[m])),
                                agree_decision=float(((p[m] > 0.5) == flat[m]).mean()), n_print=int((m & pr).sum()), n_scene=int((m & sc).sum()))
        print(f"[dev] {band}: n {int((m & pr).sum())}/{int((m & sc).sum())}  " + "  ".join(f"{k} AUROC {v['auroc']:.3f} AP {v['ap']:.3f}" for k, v in r.items()))
        print(f"       ECE fit {out['dev'][band]['reliability_fit']['ece']:.3f} cv {out['dev'][band]['reliability_cv']['ece']:.3f}  agree(PBS>0.5, K2 flat) {out['dev'][band]['agree_decision']:.3f}")
    out["dev"]["s=0 mean PBS"] = {c: float(p[(s == 0) & m_].mean()) for c, m_ in (("print", pr), ("scene", sc))}
    # comparator Platt fits (dev) for the reliability panel on test
    comp = comparators(T, conf)
    m = (s > 0) & (pr | sc)
    out["platt"] = {k: platt(v[m], y[m])[1] for k, v in comp.items()}
    # soft output (dev only)
    fin = evaluate(T, flat)[0]; qs = soft_q(T)
    q3s = qs > 0.5; b3 = T["q"] > 0.5
    drops = [(b3[(s == x) & sc].mean() - q3s[(s == x) & sc].mean(), int(((s == x) & sc).sum())) for x in sorted(set(s[s > 0]))]
    pooled = sum(d * n for d, n in drops) / sum(n for _, n in drops); worst = max([d for d, n in drops if n >= 30] or [0])
    soft = dict(print_hi=float(q3s[pr & (s >= 0.04)].mean()), scene_drop_pooled=float(pooled), scene_drop_worst=float(worst),
                s0_scene_flat=int(((~q3s) & b3 & sc & (s == 0)).sum()),
                relief_err_scene=relief_err(T, qs, sc & (s > 0)), relief_err_print=relief_err(T, qs, pr & (s > 0)),
                final=dict(print_hi=fin["print_hi"], scene_drop_pooled=fin["scene_drop_pooled"], scene_drop_worst=fin["scene_drop_worst"],
                           relief_err_scene=relief_err(T, np.where(flat, 0, T["q"]), sc & (s > 0)),
                           relief_err_print=relief_err(T, np.where(flat, 0, T["q"]), pr & (s > 0))))
    soft["promoted"] = bool(pooled <= 0.02 and worst <= 0.05 and soft["print_hi"] <= fin["print_hi"] - 0.02
                            and soft["relief_err_scene"] <= soft["final"]["relief_err_scene"] + 0.005)
    out["soft_dev"] = soft
    print(f"[dev] soft output: {json.dumps(soft)}")
    json.dump(out, open(a.out, "w"), indent=1, default=float)


def cmd_test(a):
    D = json.load(open(a.model)); M = D["model"]
    T = load(a, "test")
    assert T["cams_missing"] == 0
    conf = join_conf(T, a.conf)
    p, oc = pbs(T, M)
    y = (T["cls"] == "print").astype(float)
    comp = comparators(T, conf)
    cal = {k: (lambda v, P=P: sigmoid(((np.where(np.isfinite(v), v, P["fill"])[:, None] - np.array(P["mu"])) / np.array(P["sd"])) @ np.array(P["w"]) + P["b"]))
           for k, P in D["platt"].items()}
    out = dict(model=M, sets={})
    for st in sorted(set(T["set"])):
        U = sub(T, T["set"] == st); pu = p[T["set"] == st]; ocu = oc[T["set"] == st]
        cu = {k: v[T["set"] == st] for k, v in comp.items()}
        pr, sc = masks(U); yu = pr.astype(float); s = U["s"]
        flat = flat_final(U, g=k2(U)[0])
        res = {}
        for band, m in bands(s, pr, sc):
            r = boot_rank(U, m, {"PBS": pu, **cu}, yu)
            rel = {"PBS": reliability(pu[m], yu[m], bal_weights(yu[m]))}
            for k, f in cal.items():
                if k in cu:
                    rel[k + " (Platt on dev)"] = reliability(f(cu[k][m]), yu[m], bal_weights(yu[m]))
            res[band] = dict(rank=r, reliability=rel, n_print=int((m & pr).sum()), n_scene=int((m & sc).sum()),
                             agree_decision=float(((pu[m] > 0.5) == flat[m]).mean()),
                             k2_outcome={c: {o: float((ocu[m & (pr if c == 'print' else sc)] == o).mean()) for o in ('open', 'poor_fit', 'no_evidence')} for c in ('print', 'scene')})
        res["s=0 mean PBS"] = {c: float(pu[(s == 0) & mm].mean()) for c, mm in (("print", pr), ("scene", sc)) if ((s == 0) & mm).any()}
        out["sets"][st] = res
        print(f"== {st} (n {U['n']})")
        for band in ("0<s<0.04", "s>=0.04", "0<s<0.04 + s=0 scenes"):
            print(f"  {band}: n {res[band]['n_print']}/{res[band]['n_scene']}  ECE {res[band]['reliability']['PBS']['ece']:.3f}  agree {res[band]['agree_decision']:.3f}")
            for k, v in res[band]["rank"].items():
                print(f"    {k:50s} AUROC {v['auroc']:.3f} [{v['auroc_ci'][0]:.3f},{v['auroc_ci'][1]:.3f}]  AP {v['ap']:.3f} [{v['ap_ci'][0]:.3f},{v['ap_ci'][1]:.3f}]")
    json.dump(out, open(a.out, "w"), indent=1, default=float)


# ----------------------------------------------------------------------------------------------------------------------
REAL = [("fc_3dvi_ms", "3DVI stereo (2 frames)"), ("fc_3dvi_multi", "3DVI multi-view"), ("fc_ntex_rn", "TUM floors / near-planar (ntex, processed)"),
        ("fc_ark_sq", "ARKit TV rooms (sq)"), ("fc_ark_ns", "ARKit TV rooms (ns)"), ("fc_co3d", "CO3D flat objects"), ("fc_v2flat", "OOD v2 near-planar test items")]


def real_rows(rows):
    T = table_from_fc(rows)
    T["key"] = np.array([r["key"] for r in rows])
    return T


OUTCOME = {"switch": "open", "keep_lr": "open", "keep_region": "open"}


def pbs_record(r, M):
    """PBS from a stored row (lr0, rmax, k2_outcome); feature sets a / b only (no LR-1 in these rows)."""
    assert M["feats"] in ("a", "b"), M["feats"]
    if OUTCOME.get(r["k2_outcome"]) != "open":
        return ABSTAIN
    rm = r.get("rmax"); rm = 1.0 if rm is None or not np.isfinite(rm) else rm
    x = np.array([np.arcsinh(r["lr0"] / TAU), 0.0, rm - LAM_MAX])[FEATS[M["feats"]]]
    return float(sigmoid(((x - np.array(M["mu"])) / np.array(M["sd"])) @ np.array(M["w"]) + M["b"]))


def summarize(p, oc, lab=None):
    d = dict(n=int(len(p)), median=float(np.median(p)) if len(p) else None, mean=float(np.mean(p)) if len(p) else None,
             gt_0_5=float((p > 0.5).mean()) if len(p) else None, gt_0_9=float((p > 0.9).mean()) if len(p) else None,
             k2={o: float((oc == o).mean()) for o in ("open", "poor_fit", "no_evidence")})
    return d


def cmd_real(a):
    M = json.load(open(a.model))["model"]
    out = {}
    for f, name in REAL:
        path = os.path.join(a.fc, f + ".json.gz")
        if not os.path.exists(path):
            continue
        z = json.load(gzip.open(path, "rt"))
        rows = [r for r in z["rows"] if "error" not in r and r.get("info")]
        for r in rows:
            for k in ("info", "hyp", "regions", "rot_deg"):
                if isinstance(r[k], str):
                    r[k] = json.loads(r[k].replace("nan", "NaN"))
        T = real_rows(rows)
        p, oc = pbs(T, M)
        out[name] = summarize(p, oc) | {"file": f}
        out[name]["per_row"] = {k: float(v) for k, v in zip(T["key"], p)}
    for spec in a.rows or []:                                    # name=path:key:labelfield (e1b / e1d result rows: lr0, rmax, k2_outcome)
        name, rest = spec.split("=", 1)
        path, key, lf = rest.split(":")
        rows = json.load(open(path))[key]
        p = np.array([pbs_record(r, M) for r in rows]); oc = np.array([OUTCOME.get(r["k2_outcome"], r["k2_outcome"]) for r in rows])
        labs = np.array([str(r.get(lf)) for r in rows])
        out[name] = summarize(p, oc) | {"file": path}
        for L in sorted(set(labs)):
            out[name]["label=" + L] = summarize(p[labs == L], oc[labs == L])
        out[name]["per_row_label"] = labs.tolist(); out[name]["per_row"] = p.tolist()
    for name, d in out.items():
        print(f"{name:45s} n {d['n']:5d}  median {d['median']:.3f}  >0.5 {d['gt_0_5']:.3f}  >0.9 {d['gt_0_9']:.3f}  K2 {d['k2']}")
    json.dump(out, open(a.out, "w"), indent=1, default=float)


def main():
    ap_ = argparse.ArgumentParser()
    sp = ap_.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("dev"); p.add_argument("--data", required=True); p.add_argument("--cams_dev", required=True); p.add_argument("--out", required=True)
    p.add_argument("--conf", default=None)
    p = sp.add_parser("test"); p.add_argument("--data", required=True); p.add_argument("--cams_test", required=True)
    p.add_argument("--model", required=True); p.add_argument("--out", required=True); p.add_argument("--conf", default=None)
    p = sp.add_parser("real"); p.add_argument("--fc", required=True); p.add_argument("--model", required=True); p.add_argument("--out", required=True)
    p.add_argument("--rows", nargs="*", help="name=result.json:rows_key:label_field")
    a = ap_.parse_args()
    {"dev": cmd_dev, "test": cmd_test, "real": cmd_real}[a.cmd](a)


if __name__ == "__main__":
    main()
