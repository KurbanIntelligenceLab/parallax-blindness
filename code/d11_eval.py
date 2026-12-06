"""D11: are the frozen rule's decisions stable over consecutive windows of a long video? (exploratory; no rule or threshold changes)

Decision per window = final pipeline (frozen RBA-select + K2 fit check, e1b_eval.k2_record) from the saved decision-free fields of
refine_ba.py --decision select --lr_thresh inf --regions 3 (pass A, P = 8 processes); the frozen literal rule (a6_common.rule_record)
next to it. Pass B = the same refine_ba on the same base outputs with another process layout (P = 7), which re-draws only the 1,500-point
RAFT subsample of each frame (E3's noise floor of the rule).
Measures, per group (real 3D: phone rooms, ScanNet++ scene twins; prints: phone screens, ScanNet++ print twins):
  flicker      share of adjacent window pairs (same video, starts 1 frame apart, both windows built) whose flatten decisions differ
  flicker_lagg the same for windows whose starts differ by one frame gap g (consecutive frames of one window become those of the next)
  redraw       share of windows whose flatten decision differs between pass A and pass B (same input, new RAFT subsample)
  per video    real: flattened in >= 1 window; prints: flattened in the majority (> 50 %) of its windows; share of windows flattened
95 % CIs: a6_common.boot_ci, 2,000 draws, seed 0, cluster = video (phone clip / ScanNet++ recording segment of one class). ScanNet++
real windows are also reported with GT relief >= 0.02 only (E2's scene criterion: flattening a near-planar view is not an error).

  python d11_eval.py --phone_windows W.json --phone_outs 'GLOB' --spp_windows W.json --spp_outs 'GLOB' --out PREFIX [--check]
"""
import argparse, glob, json, os, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a6_common import boot_ci, central_mask, plane_resid, relief, rule_record, seq_key
from e1b_eval import k2_record

MIN_RELIEF = 0.02


def find(outs, sub, sd):
    k = seq_key(sd) + ".npz"
    for o in outs:
        f = os.path.join(o, sub, "vggt", k)
        if os.path.exists(f):
            return f
    return None


def lite(f):
    if f is None:
        return None
    z = np.load(f, allow_pickle=True)
    return {k: z[k] for k in ("rba_hyp", "rba_regions", "rba_info", "rba_gate") if k in z.files}


def window_row(w, outs, gt=False):
    fa, fb, fbase = find(outs, "rba_raw", w["sd"]), find(outs, "rba_raw_b", w["sd"]), find(outs, "base", w["sd"])
    za, zb = lite(fa), lite(fb)
    ka, kb = k2_record(za), k2_record(zb) if zb is not None else {"k2_switch": None, "k2_outcome": "missing"}
    fr = rule_record(za)
    r = dict(w, k2=bool(ka["k2_switch"]), k2_outcome=ka["k2_outcome"], k2_b=kb["k2_switch"], k2_b_outcome=kb["k2_outcome"],
             frozen=bool(fr["switch"]), frozen_outcome=fr["outcome"], lr0=fr.get("lr0"), have_a=fa is not None, have_b=fb is not None)
    if fbase is not None:
        r["r_base"] = relief(np.load(fbase)["depth_z"][0].astype(np.float64))[0]
    if gt and w["label"] == 0:
        z = np.load(os.path.join(w["sd"], "gt_depth.npz"))["depth"][0].astype(np.float64)
        m = central_mask(*z.shape) & (z > 0)
        r["r_gt"] = plane_resid(np.where(z > 0, 1.0 / np.maximum(z, 1e-9), 0), m) if m.sum() >= 100 else float("nan")
    return r


def pairs(rows, lag, key="k2"):
    """Adjacent pairs (start difference == lag) inside one video, both windows built; returns [(video, changed)]."""
    by = defaultdict(dict)
    for r in rows:
        by[r["seq"]][r["start"]] = r
    out = []
    for v, d in by.items():
        for st, r in d.items():
            q = d.get(st + lag)
            if q is not None:
                out.append((v, bool(r[key]) != bool(q[key])))
    return out


def share(vals, groups):
    v = np.asarray(vals, float)
    return {"n": int(len(v)), "rate": float(v.mean()) if len(v) else float("nan"), "ci": boot_ci(v, groups) if len(v) else [float("nan")] * 2,
            "count": int(v.sum()), "videos": int(len(set(groups)))}


def group_stats(rows, lag_g, key="k2"):
    st = {}
    p1 = pairs(rows, 1, key)
    st["flicker"] = share([c for _, c in p1], [v for v, _ in p1])
    pg = pairs(rows, lag_g, key) if lag_g else []
    st["flicker_lagg"] = share([c for _, c in pg], [v for v, _ in pg]) if pg else None
    rb = [r for r in rows if r["k2_b"] is not None]
    st["redraw"] = share([bool(r["k2"]) != bool(r["k2_b"]) for r in rb], [r["seq"] for r in rb])
    st["flattened"] = share([bool(r[key]) for r in rows], [r["seq"] for r in rows])
    by = defaultdict(list)
    for r in rows:
        by[r["seq"]].append(bool(r[key]))
    vids = sorted(by)
    st["videos"] = len(vids)
    st["video_any"] = sum(any(by[v]) for v in vids)
    st["video_majority"] = sum(np.mean(by[v]) > 0.5 for v in vids)
    st["per_video"] = {v: {"n": len(by[v]), "flattened": int(sum(by[v])),
                           "changes": int(sum(c for vv, c in p1 if vv == v))} for v in vids}
    oc = defaultdict(int)
    for r in rows:
        oc[r["k2_outcome"]] += 1
    st["outcomes"] = dict(oc)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phone_windows"); ap.add_argument("--phone_outs")
    ap.add_argument("--spp_windows"); ap.add_argument("--spp_outs")
    ap.add_argument("--out", required=True); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    res, allrows = {}, []
    for name, wf, og, gt in [("phone", a.phone_windows, a.phone_outs, False), ("spp", a.spp_windows, a.spp_outs, True)]:
        if not wf:
            continue
        W = json.load(open(wf))["windows"]
        built = [w for w in W if w.get("ok", True) and w.get("sd")]
        outs = sorted(glob.glob(og))
        if a.check:
            na = sum(find(outs, "rba_raw", w["sd"]) is not None for w in built)
            nb = sum(find(outs, "rba_raw_b", w["sd"]) is not None for w in built)
            nbase = sum(find(outs, "base", w["sd"]) is not None for w in built)
            print(f"[d11 check] {name}: windows {len(W)}, built {len(built)}, base {nbase}, rba A {na}, rba B {nb}", flush=True)
            continue
        rows = [window_row(w, outs, gt) for w in built]
        for r in rows:
            r["set"] = name
        allrows += rows
        gap = {w["seq"]: w["gap"] for w in built}
        res[name] = {"n_windows_planned": len(W), "n_built": len(built), "n_missing_a": sum(not r["have_a"] for r in rows),
                     "n_missing_b": sum(not r["have_b"] for r in rows), "skipped": {}}
        for w in W:
            if not w.get("ok", True):
                res[name]["skipped"][w.get("reason")] = res[name]["skipped"].get(w.get("reason"), 0) + 1
        for lab, gname in [(0, "real"), (1, "print")]:
            R = [r for r in rows if r["label"] == lab and r["have_a"]]
            if not R:
                continue
            lag = int(np.median([gap[r["seq"]] for r in R]))
            if name == "phone":
                # per-video lag = that clip's own gap
                st = group_stats(R, 0)
                pg = [p for v in sorted({r["seq"] for r in R}) for p in pairs([r for r in R if r["seq"] == v], gap[v])]
                st["flicker_lagg"] = share([c for _, c in pg], [v for v, _ in pg])
                st["frozen_literal"] = group_stats(R, 0, key="frozen")["flicker"]
                for kind in ("sweep", "rot"):
                    Rk = [r for r in R if r["kind"] == kind]
                    if Rk:
                        st[f"kind_{kind}"] = {k: v for k, v in group_stats(Rk, 0).items() if k != "per_video"}
            else:
                st = group_stats(R, lag)
                st["frozen_literal"] = group_stats(R, lag, key="frozen")["flicker"]
                if lab == 0:
                    Rg = [r for r in R if np.isfinite(r.get("r_gt", np.nan)) and r["r_gt"] >= MIN_RELIEF]
                    stg = group_stats(Rg, lag)
                    st["relief_ge_0.02"] = {k: v for k, v in stg.items() if k != "per_video"}
                    st["relief_ge_0.02"]["n_windows"] = len(Rg)
                sw = np.array([r["s_win"] for r in R], float)
                st["s_win_quantiles"] = np.nanpercentile(sw, [10, 25, 50, 75, 90]).tolist()
                for lo, hi in [(0, 0.02), (0.02, 0.04), (0.04, 0.1), (0.1, 10)]:
                    Rs = [r for r in R if lo <= r["s_win"] < hi]
                    if Rs:
                        st[f"s_{lo}-{hi}"] = {"n": len(Rs), "flattened": float(np.mean([r["k2"] for r in Rs])),
                                               "flicker": share(*zip(*[(c, v) for v, c in pairs(Rs, 1)])) if pairs(Rs, 1) else None}
            st["lag_g"] = lag
            res[name][gname] = st
    if a.check:
        return
    json.dump(res, open(a.out + ".json", "w"), indent=1, default=float)
    with open(a.out + "_rows.jsonl", "w") as f:
        for r in allrows:
            f.write(json.dumps(r, default=float) + "\n")
    for name, d in res.items():
        for g in ("real", "print"):
            if g in d:
                s = d[g]
                print(f"[d11] {name} {g}: windows {s['flattened']['n']} ({s['videos']} videos), flattened {s['flattened']['rate']:.3f}, "
                      f"flicker {s['flicker']['rate']:.3f} [{s['flicker']['ci'][0]:.3f}, {s['flicker']['ci'][1]:.3f}] (n pairs {s['flicker']['n']}), "
                      f"redraw {s['redraw']['rate']:.3f}, any {s['video_any']}/{s['videos']}, majority {s['video_majority']}/{s['videos']}", flush=True)


if __name__ == "__main__":
    main()
