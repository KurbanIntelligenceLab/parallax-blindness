"""E1d evaluation (read once on Test, by the reading of the [E1d][PRE-REG] line in ops/LOG.md): OULU-NPU real faces vs print attacks.

No method code. The decision is re-read from the saved decision-free fields of refine_ba.py --decision select --lr_thresh inf
--regions 3 (rba_raw) with e1b_eval.k2_record: final pipeline = frozen RBA-select (LR0 > 5000, LR0 >= LR-1, max 3x3 region gain
< 0.3 over regions with >= 100 points) with the K2 fit check (f9_fitcheck.gate_f9 "min2nf", c = 0). The frozen literal gate
(a6_common.rule_record) is reported next to it. A flattened frame 0 is an exact plane (relief 0).
Relief (base VGGT, frame 0, a6_common.relief = relative plane residual of the inverse depth):
  r_face = inside the eye-based face ellipse of the window (e1d_oulu.py: centre 0.45 IED below the eye midpoint, semi-axes 0.95 /
           1.35 IED, frame-a eyes), primary;  r_crop = central 80 % of the 518 crop (harness region), secondary.
"3D" = r > 0.01 (q = r / 0.02 > 0.5 with the GT relief of a flat print floored at 0.02, as E1b / A6b); the same call is used for
real faces (their relief is not measured). After the rule: 3D and not flattened.
Clusters: subject (user id) for every interval (2000 draws, seed 0); pairs: (phone, session, user) = the real video and its two
print videos of the same person, phone and session.

  python -I e1d_eval.py --win DIR --outs 'GLOB' --out PREFIX [--check] [--label TEXT]
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a6_common import FLOOR, relief, rule_record, boot_ci
from e1b_eval import find, k2_record
from e1d_oulu import ellipse_mask, s_bin, sheet_class, BINS

BLAB = ["<0.02", "0.02-0.04", "0.04-0.1", ">=0.1"]
R3D = 0.5 * FLOOR                       # r > 0.01
# pre-registered reading constants (ops/LOG.md [E1d][PRE-REG]); see verdict()
FOOL_P, FOOL_LO, FLOOR_REAL = 0.50, 0.38, 0.38
AUC_OVERLAP = 0.70
BASE_MIN_FOR_B = 0.20
REAL_DROP_MAX = 0.02
MIN_B04_N, MIN_B04_USERS = 30, 8
N_BOOT = 2000


# ----------------------------------------------------------------------------------------------------------------- statistics

def auroc(pos, neg):
    """P(pos > neg) + 0.5 P(pos == neg) (Mann-Whitney)."""
    pos = np.asarray(pos, float); neg = np.sort(np.asarray(neg, float))
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    lo = np.searchsorted(neg, pos, "left"); hi = np.searchsorted(neg, pos, "right")
    return float(np.mean((lo + 0.5 * (hi - lo)) / len(neg)))


def auroc_ci(rows, key, n_boot=N_BOOT, seed=0):
    """AUROC of rows[key] real (positive) vs print, with a subject-cluster bootstrap."""
    users = sorted({r["user"] for r in rows})
    by = {u: [r for r in rows if r["user"] == u] for u in users}
    f = lambda rr: auroc([r[key] for r in rr if r["cls"] == "real"], [r[key] for r in rr if r["cls"] == "print"])
    est = f(rows)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        rr = [r for i in rng.integers(0, len(users), len(users)) for r in by[users[i]]]
        draws.append(f(rr))
    draws = np.array(draws, float); draws = draws[np.isfinite(draws)]
    return est, ([float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if len(draws) else [float("nan")] * 2)


def triples(rows):
    """{(phone, session, user): (real row, [print rows])} for triples with a real window and >= 1 print window."""
    t = {}
    for r in rows:
        t.setdefault((r["phone"], r["session"], r["user"]), {"real": [], "print": []}).setdefault(r["cls"], []).append(r)
    return {k: (v["real"][0], v["print"]) for k, v in t.items() if v.get("real") and v.get("print")}


def paired(rows, key):
    """Paired AUROC (per triple: share of its prints with a lower value than the real video, ties 1/2) and paired P(3D) difference."""
    T = triples(rows)
    w, d3, g, ratio = [], [], [], []
    for k, (re_, pr) in sorted(T.items()):
        w.append(np.mean([1.0 if re_[key] > p[key] else 0.5 if re_[key] == p[key] else 0.0 for p in pr]))
        d3.append(np.mean([p["b3d"] for p in pr]) - float(re_["b3d"]))
        ratio += [p[key] / re_[key] for p in pr if re_[key] > 0]
        g.append(k[2])
    w = np.array(w); d3 = np.array(d3)
    return dict(n_triples=len(w), users=len(set(g)), auc=float(w.mean()) if len(w) else float("nan"), auc_ci=boot_ci(w, g) if len(w) else [float("nan")] * 2,
                d3d_print_minus_real=float(d3.mean()) if len(d3) else float("nan"), d3d_ci=boot_ci(d3, g) if len(d3) else [float("nan")] * 2,
                ratio_print_over_real_median=float(np.median(ratio)) if ratio else float("nan"))


def stats(rows, k3="b3d", ka="a3d"):
    if not rows:
        return dict(n=0)
    b = np.array([r[k3] for r in rows], float); a = np.array([r[ka] for r in rows], float)
    g = [r["user"] for r in rows]
    sw = np.array([r["k2_switch"] for r in rows], float); gate = np.array([r["k2_gate"] for r in rows], float)
    oc = [r["k2_outcome"] for r in rows]
    return dict(n=len(rows), users=len(set(g)), base=float(b.mean()), base_ci=boot_ci(b, g), after=float(a.mean()), after_ci=boot_ci(a, g),
                diff=float((a - b).mean()), diff_ci=boot_ci(a - b, g), flatten=float(sw.mean()), flatten_ci=boot_ci(sw, g), gate_open=float(gate.mean()),
                keep=float(np.mean([o in ("keep_lr", "keep_region") for o in oc])), keep_lr=float(np.mean([o == "keep_lr" for o in oc])),
                keep_region=float(np.mean([o == "keep_region" for o in oc])), abstain=float(np.mean([o in ("poor_fit", "no_evidence") for o in oc])),
                no_evidence=float(np.mean([o == "no_evidence" for o in oc])), poor_fit=float(np.mean([o == "poor_fit" for o in oc])),
                frozen_flatten=float(np.mean([r["frozen_switch"] for r in rows])),
                r_median=float(np.nanmedian([r["r_face"] for r in rows])), r_p10=float(np.nanpercentile([r["r_face"] for r in rows], 10)),
                r_p90=float(np.nanpercentile([r["r_face"] for r in rows], 90)), rcrop_median=float(np.nanmedian([r["r_crop"] for r in rows])),
                s_median=float(np.nanmedian([r["s"] for r in rows])))


def ci(st, k, nd=2):
    if not st.get("n"):
        return "–"
    lo, hi = st[k + "_ci"]
    return f"{st[k]:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


# ----------------------------------------------------------------------------------------------------------------- rows

def row_of(w, outs):
    sd = os.path.join(w["root"], "sq", w["win"])
    zb = find(outs, "base", sd)
    if zb is None:
        return None
    pred = zb["depth_z"][0].astype(np.float64)
    h, wd = pred.shape
    ep = list(w["ellipse_crop"]); k = h / 518.0
    ep = [ep[0] * k, ep[1] * k, ep[2] * k, ep[3] * k, ep[4]]
    m = ellipse_mask(ep, h, wd)
    r_face, _, n_face = relief(pred, mask=m)
    r_crop, _, _ = relief(pred)
    zr = find(outs, "rba_raw", sd)
    rec = rule_record(zr); k2 = k2_record(zr)
    zf = find(outs, "final", sd)
    rf = relief(zf["depth_z"][0].astype(np.float64), mask=m)[0] if zf is not None else float("nan")
    row = dict(win=w["win"], cls=w["cls"], file=w["file"], phone=w["phone"], session=w["session"], user=w["user"], s=w["s"],
               s_f080=w.get("s_f080", float("nan")), s_f125=w.get("s_f125", float("nan")), bin=w["bin"], scale=w["scale"], ied=w["ied"],
               r_face=r_face, n_face=n_face, r_crop=r_crop, r_face_final=rf, frozen_outcome=rec["outcome"], frozen_switch=bool(rec["switch"]),
               lr0=rec.get("lr0"), rmax=rec.get("rmax"), rot=rec.get("rot"), fit=rec.get("fit"), sheet=w.get("sheet"), **k2)
    row["b3d"] = bool(r_face > R3D); row["a3d"] = bool(row["b3d"] and not row["k2_switch"])
    row["b3d_crop"] = bool(r_crop > R3D); row["a3d_crop"] = bool(row["b3d_crop"] and not row["k2_switch"])
    return row


# ----------------------------------------------------------------------------------------------------------------- verdict

def verdict(res):
    """Pre-registered reading (constants above)."""
    pa = res["all|print"]; ra = res["all|real"]; pq = res["paired_face"]
    va = "NO DATA"
    if pa.get("n"):
        if pa["base"] >= FOOL_P and pa["base_ci"][0] > FOOL_LO and pq["auc"] <= AUC_OVERLAP:
            va = "FOOLED"
        elif pa["base_ci"][1] < FLOOR_REAL:
            va = "NOT FOOLED"
        elif pa["base"] >= FOOL_P and pa["base_ci"][0] > FOOL_LO:
            va = "READ AS 3D BUT SEPARATED (paired AUROC > 0.70)"
        else:
            va = "UNCLEAR"

    def vb(p, r):
        if not p.get("n"):
            return "NO DATA"
        if p["base"] < BASE_MIN_FOR_B:
            return "NOTHING TO FIX (base P(3D) of prints < 0.20)"
        drop_real = -r["diff"] if r.get("n") else float("nan")
        if p["diff_ci"][1] < 0 and drop_real <= REAL_DROP_MAX:
            return "TRANSFERS"
        return f"DOES NOT TRANSFER (print after - base CI upper {p['diff_ci'][1]:+.3f}; real drop {drop_real:.3f})"
    b_all = vb(pa, ra)
    p4, r4 = res["ge04|print"], res["ge04|real"]
    if p4.get("n", 0) >= MIN_B04_N and p4.get("users", 0) >= MIN_B04_USERS:
        b_04 = vb(p4, r4)
    else:
        b_04 = f"NOT TESTABLE (prints with s >= 0.04: n {p4.get('n', 0)}, users {p4.get('users', 0)})"
    return dict(A=va, B_all=b_all, B_s04=b_04)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", required=True, help="e1d_oulu.py select output folder (windows.json, sq/)")
    ap.add_argument("--outs", required=True, help="glob of output roots (base / rba_raw / final)")
    ap.add_argument("--out", required=True); ap.add_argument("--check", action="store_true", help="only count outputs")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    outs = sorted(glob.glob(a.outs))
    J = json.load(open(os.path.join(a.win, "windows.json")))
    W = J["windows"]
    for w in W:
        w["root"] = a.win
    rows, missing = [], []
    for w in W:
        r = row_of(w, outs)
        (rows.append(r) if r is not None else missing.append(w["win"]))
    have = {r["win"] for r in rows}
    print(f"[e1d_eval] {a.label} outputs in {len(outs)} dirs; windows with base output {len(rows)}/{len(W)} "
          f"(real {sum(r['cls'] == 'real' for r in rows)}, print {sum(r['cls'] == 'print' for r in rows)}, replay {sum(r['cls'] == 'replay' for r in rows)}); "
          f"rba fields {sum(r['k2_outcome'] != 'missing' for r in rows)}, final {sum(np.isfinite(r['r_face_final']) for r in rows)}")
    if a.check:
        return
    prim = [r for r in rows if r["cls"] in ("real", "print")]
    res = {}
    L = [f"# E1d tables (e1d_eval.py; {a.label})", "",
         f"Windows with output: {len(rows)} of {len(W)} selected ({J['n_videos']} videos; dropped at selection {len(J['dropped'])}).", ""]
    L += ["## Base VGGT and the final rule, by class and s bin (r_face; cluster = subject)", "",
          "| class | s | n (users) | base P(3D) | after P(3D) | after − base | flattened | gate open | keep (LR / region) | abstain (no ev. / poor fit) | r_face median [p10, p90] | r_crop median |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cl in ("real", "print", "replay"):
        for bi in ["all"] + list(range(len(BINS))) + ["ge02", "ge04"]:
            rr = [r for r in rows if r["cls"] == cl and (True if bi == "all" else (r["bin"] >= {"ge02": 1, "ge04": 2}[bi] if isinstance(bi, str) else r["bin"] == bi))]
            st = stats(rr)
            res[f"{bi}|{cl}"] = st
            if st["n"]:
                lab = {"all": "all", "ge02": "≥0.02", "ge04": "≥0.04"}.get(bi, BLAB[bi] if isinstance(bi, int) else bi)
                L.append(f"| {cl} | {lab} | {st['n']} ({st['users']}) | {ci(st, 'base')} | {ci(st, 'after')} | {ci(st, 'diff', 3)} | {st['flatten']:.3f} | "
                         f"{st['gate_open']:.2f} | {st['keep']:.2f} ({st['keep_lr']:.2f} / {st['keep_region']:.2f}) | {st['abstain']:.2f} ({st['no_evidence']:.2f} / {st['poor_fit']:.2f}) | "
                         f"{st['r_median']:.4f} [{st['r_p10']:.4f}, {st['r_p90']:.4f}] | {st['rcrop_median']:.4f} |")
    # separability of the base relief
    res["auc_face"] = auroc_ci(prim, "r_face"); res["auc_crop"] = auroc_ci(prim, "r_crop")
    res["paired_face"] = paired(prim, "r_face"); res["paired_crop"] = paired([dict(r, b3d=r["b3d_crop"]) for r in prim], "r_crop")
    L += ["", "## Does base VGGT separate real faces from prints? (AUROC of r, real = positive; cluster = subject)", "",
          "| measure | pooled AUROC | paired AUROC (triples, users) | paired P(3D) print − real | median r print / r real (pairs) |", "|---|---|---|---|---|"]
    nc = [r for r in prim if r["cls"] == "real" or sheet_class(r["sheet"]) != "crossing"]
    res["auc_face_nocross"] = auroc_ci(nc, "r_face"); res["paired_face_nocross"] = paired(nc, "r_face")
    for nm, k in (("r_face", "face"), ("r_crop", "crop"), ("r_face, prints with sheet class not 'crossing'", "face_nocross")):
        e, c = res[f"auc_{k}"]; p = res[f"paired_{k}"]
        L.append(f"| {nm} | {e:.3f} [{c[0]:.3f}, {c[1]:.3f}] | {p['auc']:.3f} [{p['auc_ci'][0]:.3f}, {p['auc_ci'][1]:.3f}] ({p['n_triples']}, {p['users']}) | "
                 f"{p['d3d_print_minus_real']:+.3f} [{p['d3d_ci'][0]:+.3f}, {p['d3d_ci'][1]:+.3f}] | {p['ratio_print_over_real_median']:.2f} |")
    L += ["", "## Prints by sheet check (does the crop lie on the printed sheet? e1d_oulu.sheet_class)", "",
          "| sheet class | n (users) | base P(3D) | after P(3D) | flattened | r_face median |", "|---|---|---|---|---|---|"]
    for sc in ("verified", "undetermined", "crossing", "n/a", "not crossing"):
        rr = [r for r in prim if r["cls"] == "print" and (sheet_class(r["sheet"]) != "crossing" if sc == "not crossing" else sheet_class(r["sheet"]) == sc)]
        st = stats(rr)
        res[f"sheet_{sc}|print"] = st
        if st["n"]:
            L.append(f"| {sc} | {st['n']} ({st['users']}) | {ci(st, 'base')} | {ci(st, 'after')} | {st['flatten']:.3f} | {st['r_median']:.4f} |")
    # crop-region P(3D)
    L += ["", "## Whole-crop relief (central 80 %), secondary", "", "| class | n | base P(3D) | after P(3D) |", "|---|---|---|---|"]
    for cl in ("real", "print", "replay"):
        st = stats([r for r in rows if r["cls"] == cl], "b3d_crop", "a3d_crop")
        res[f"crop|{cl}"] = st
        if st["n"]:
            L.append(f"| {cl} | {st['n']} | {ci(st, 'base')} | {ci(st, 'after')} |")
    # by phone
    L += ["", "## By phone (all s)", "", "| phone | real n | real P(3D) base / after | print n | print P(3D) base / after | print flattened | s median real / print |", "|---|---|---|---|---|---|---|"]
    for ph in sorted({r["phone"] for r in prim}):
        sr = stats([r for r in prim if r["phone"] == ph and r["cls"] == "real"]); sp = stats([r for r in prim if r["phone"] == ph and r["cls"] == "print"])
        res[f"phone{ph}"] = dict(real=sr, print=sp)
        if sr["n"] and sp["n"]:
            L.append(f"| {ph} | {sr['n']} | {sr['base']:.2f} / {sr['after']:.2f} | {sp['n']} | {sp['base']:.2f} / {sp['after']:.2f} | {sp['flatten']:.3f} | {sr['s_median']:.4f} / {sp['s_median']:.4f} |")
    # focal sensitivity of the s >= 0.04 pool
    for fk in ("s_f080", "s_f125"):
        for cl in ("real", "print"):
            res[f"ge04_{fk}|{cl}"] = stats([r for r in prim if r["cls"] == cl and np.isfinite(r[fk]) and r[fk] >= 0.04])
    L += ["", "## s ≥ 0.04 pool under f × 0.8 / × 1.25", ""]
    for fk in ("s_f080", "s_f125"):
        p, q = res[f"ge04_{fk}|print"], res[f"ge04_{fk}|real"]
        L.append(f"- {fk}: print n {p.get('n', 0)} base {p.get('base', float('nan')):.2f} after {p.get('after', float('nan')):.2f}; real n {q.get('n', 0)} "
                 f"base {q.get('base', float('nan')):.2f} after {q.get('after', float('nan')):.2f}")
    # consistency checks
    fl = [r for r in rows if r["k2_switch"]]
    lit = sum(r["frozen_switch"] == r["k2_switch"] for r in rows)
    L += ["", "## Checks", "",
          f"- frozen-literal and K2 decisions equal in {lit} / {len(rows)} windows",
          f"- flattened windows: r_face of the final output max {max([r['r_face_final'] for r in fl], default=float('nan')):.2e} (n {len(fl)})",
          f"- missing outputs: {len(missing)}"]
    res["verdict"] = verdict(res)
    v = res["verdict"]
    L += ["", f"**Reading (pre-registered constants):** A printed faces fool VGGT: {v['A']}; B the method transfers (all s): {v['B_all']}; "
          f"B (s ≥ 0.04): {v['B_s04']}"]
    json.dump(dict(label=a.label, res=res, rows=rows, missing=missing), open(a.out + ".json", "w"), indent=1, default=float)
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
