"""E1c evaluation (read once, by the reading of the [E1c][PRE-SPEC] line in ops/LOG.md): PlanarTrack picture / poster / screen windows.

Same measures as E1b (e1b_eval.py row_of / stats imported, not edited): relief r of the base VGGT frame 0 over the central 80 % of
the 518 crop, q = r / 0.02 (flat truth), 3D iff q > 0.5; final decision = frozen RBA-select + K2 fit check re-read from rba_raw;
a flattened window has q = 0. Cluster for the bootstrap = sequence (2000 draws, seed 0, boot_ci). Classes and content labels come
from the labels file made by eye before any model output (labels.json: seq -> class, content, note; win -> screen_motion).

  python -I e1c_eval.py --sel DIR --labels labels.json --outs 'GLOB' --out PREFIX [--check]
"""
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a6_common import FLOOR
from e1b_eval import row_of, stats, fmt, s_bin, BLAB, FOOL_P, FOOL_LO, FLOOR_REAL, BASE_MIN_FOR_B

MAIN = ("picture", "poster", "screen_static")             # pooled main group (pre-spec); screen_moving reported apart


def group_of(lab, w):
    c = lab["seq"][w["seq"]]["class"]
    if c == "screen":
        return "screen_static" if lab["win"].get(w["win"], {}).get("screen_motion") == "static" else "screen_moving"
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sel", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--outs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--check", action="store_true", help="only count outputs (smoke run)")
    a = ap.parse_args()
    outs = sorted(glob.glob(a.outs))
    lab = json.load(open(a.labels))
    W = json.load(open(os.path.join(a.sel, "windows.json")))["windows"]
    W = [w for w in W if lab["seq"][w["seq"]]["class"] in ("picture", "poster", "screen")]
    rows = []
    for w in W:
        r = row_of(os.path.join(a.sel, "sq", w["win"]), outs)
        if r is None:
            continue
        r.update(win=w["win"], obj=w["seq"], group=group_of(lab, w), content=lab["seq"][w["seq"]]["content"], s=w["s"], bin=s_bin(w["s"]),
                 bin_f080=s_bin(w["s_f080"]), bin_f125=s_bin(w["s_f125"]), scale=w["scale"], side=w["box"][2], mb=w["attr"]["MB"])
        r["q"] = r["r"] / FLOOR
        r["b3d"] = bool(r["q"] > 0.5)
        r["a3d"] = bool(r["b3d"] and not r["k2_switch"])
        rows.append(r)
    print(f"[e1c_eval] outputs in {len(outs)} dirs; windows with output {len(rows)}/{len(W)}")
    if a.check:
        print(f"  base {len(rows)}, rba fields {sum(r['k2_outcome'] != 'missing' for r in rows)}, final {sum(r['r_final_frozen'] == r['r_final_frozen'] for r in rows)}")
        return
    res = {}
    hdr = ["| group | s | n (seq.) | base P(3D) | after P(3D) | after − base | flattened | keep | abstain (no ev. / poor fit) | r median |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    def line(name, bi, st):
        return (f"| {name} | {'≥0.04' if bi == 'ge04' else ('all' if bi == 'all' else BLAB[bi])} | {st['n']} ({st['clusters']}) | {fmt(st, 'base')} | "
                f"{fmt(st, 'after')} | {fmt(st, 'diff')} | {fmt(st, 'flatten')} | {st['keep']:.2f} | {st['abstain']:.2f} "
                f"({st['no_evidence']:.2f} / {st['poor_fit']:.2f}) | {st['r_median']:.4f} |")
    def sel_bin(rr, bi):
        return [r for r in rr if (True if bi == "all" else (r["bin"] >= 2 if bi == "ge04" else r["bin"] == bi))]
    L = ["# E1c tables (e1c_eval.py; read once)", "", "## Main group (picture + poster + static screen) and per class, by s bin (cluster = sequence)", ""] + hdr
    groups = [("main", lambda r: r["group"] in MAIN)] + [(g, (lambda g: lambda r: r["group"] == g)(g)) for g in MAIN + ("screen_moving",)]
    for name, f in groups:
        for bi in list(range(4)) + ["ge04", "all"]:
            st = stats(sel_bin([r for r in rows if f(r)], bi))
            res[f"{name}|{bi}"] = st
            if st["n"]:
                L.append(line(name, bi, st))
    L += ["", "## Main group by content label", ""] + hdr
    for c in ("deep", "objects", "flat"):
        for bi in list(range(4)) + ["ge04"]:
            st = stats(sel_bin([r for r in rows if r["group"] in MAIN and r["content"] == c], bi))
            res[f"content:{c}|{bi}"] = st
            if st["n"]:
                L.append(line(c, bi, st))
    L += ["", "## Main group, s ≥ 0.04: sequence attribute motion blur (MB) and focal re-binning", "", "| subset | n (seq.) | base P(3D) | after P(3D) | flattened |", "|---|---|---|---|---|"]
    for name, rr in (("MB = 0", [r for r in rows if r["group"] in MAIN and r["bin"] >= 2 and r["mb"] == 0]),
                     ("MB = 1", [r for r in rows if r["group"] in MAIN and r["bin"] >= 2 and r["mb"] == 1]),
                     ("f x0.8", [r for r in rows if r["group"] in MAIN and r["bin_f080"] >= 2]),
                     ("f x1.25", [r for r in rows if r["group"] in MAIN and r["bin_f125"] >= 2])):
        st = stats(rr); res[f"main|ge04|{name}"] = st
        if st["n"]:
            L.append(f"| {name} | {st['n']} ({st['clusters']}) | {st['base']:.2f} | {st['after']:.2f} | {st['flatten']:.2f} |")
    L += ["", "## Per sequence (main group, all s)", "", "| sequence | group | content | n | base P(3D) | flattened | abstain | r median |", "|---|---|---|---|---|---|---|---|"]
    for o in sorted({r["obj"] for r in rows if r["group"] in MAIN}):
        rr = [r for r in rows if r["obj"] == o and r["group"] in MAIN]
        L.append(f"| {o} | {rr[0]['group']} | {rr[0]['content']} | {len(rr)} | {np.mean([r['b3d'] for r in rr]):.2f} | {np.mean([r['k2_switch'] for r in rr]):.2f} | "
                 f"{np.mean([r['k2_outcome'] in ('poor_fit', 'no_evidence') for r in rr]):.2f} | {np.median([r['r'] for r in rr]):.4f} |")
    m = res["main|ge04"]
    if m.get("n"):
        va = "FOOLED" if (m["base"] >= FOOL_P and m["base_ci"][0] > FOOL_LO) else ("NOT FOOLED" if m["base_ci"][1] < FLOOR_REAL else "UNCLEAR")
        vb = "NOTHING TO FIX (base P(3D) < 0.20)" if m["base"] < BASE_MIN_FOR_B else ("TRANSFERS" if m["diff_ci"][1] < 0 else "DOES NOT TRANSFER")
    else:
        va = vb = "NO DATA"
    res["verdict"] = dict(A_fooled=va, B_transfer=vb)
    sb = np.array([r["s"] for r in rows if r["group"] in MAIN])
    res["s_dist"] = dict(n=len(sb), below_002=float(np.mean(sb < 0.02)) if len(sb) else None, median=float(np.median(sb)) if len(sb) else None)
    L += ["", f"**Verdict (pre-spec reading, main group, s ≥ 0.04):** A fooled: {va}; B transfer: {vb}. "
              f"s distribution: median {res['s_dist']['median']:.3f}, share below 0.02 {res['s_dist']['below_002']:.2f} (n {len(sb)})"]
    json.dump(dict(res=res, rows=rows), open(a.out + ".json", "w"), indent=1, default=float)
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
