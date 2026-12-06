"""Markdown tables (Turkish) of ops/reports/A6_real_flat.md, printed from the JSON files of a6_flat_eval.py and a6_3dvi.py so that every
number of the report can be regenerated:   a6_report_tables.py --ntex ntex_rn.json --v2flat v2flat.json --dvi 3dvi_eval.json
Everything is recomputed from the per-window rows (r_pred, r_gt, outcome, switch), nothing is re-run."""
import argparse, json
import numpy as np


def frac(rows, f):
    return float(np.mean([f(r) for r in rows])) if rows else float("nan")


def pct(x, nd=0):
    return "-" if x != x else f"{100 * x:.{nd}f}"


def compact_table(ntex, v2flat):
    """The one table of section 1-2 of the report: floors, near-planar test items and the 3D control side by side, per s (%)."""
    fl, npl, ctrl = ntex["rows"], v2flat["flat_rows"], v2flat["control_rows"]
    L = ["| s | zemin n | zemin 3B | zemin düzleştirir | yakın-düz n | yakın-düz 3B | düzleştirir | 3B kontrol n | düzleştirir |", "|---|---|---|---|---|---|---|---|---|"]
    for s in [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, "s>0"]:
        sel = (lambda r: r["s"] == s) if s != "s>0" else (lambda r: r["s"] > 0)
        a, b, c = [r for r in fl if sel(r)], [r for r in npl if sel(r)], [r for r in ctrl if sel(r)]
        L.append(f"| {s} | {len(a)} | {pct(frac(a, lambda r: r['r_pred'] > 0.01))} | {pct(frac(a, lambda r: r['switch']), 1)} | {len(b)} | "
                 f"{pct(frac(b, lambda r: r['r_pred'] > 0.01))} | {pct(frac(b, lambda r: r['switch']), 1)} | {len(c)} | {pct(frac(c, lambda r: r['switch']), 1)} |")
    return "\n".join(L)


def floors_table(ntex, v2flat):
    rows = ntex["rows"]
    ctrl = v2flat["control_rows"]
    L = ["| s | pencere | r tahmin (medyan) | taban 3B, r>0.01 (%) | RBA düzleştirir (%) | RBA sonrası 3B (%) | kontrol: pencere | kontrol: düzleştirir (%) |",
         "|---|---|---|---|---|---|---|---|"]
    for s in sorted({r["s"] for r in rows}):
        rr = [r for r in rows if r["s"] == s]
        cc = [r for r in ctrl if r["s"] == s]
        lab = f"{s:g}" if s > 0 else "0 (dönme)"
        L.append(f"| {lab} | {len(rr)} | {np.median([r['r_pred'] for r in rr]):.4f} | {pct(frac(rr, lambda r: r['q'] > 0.5))} | "
                 f"{pct(frac(rr, lambda r: r['switch']), 1)} | {pct(frac(rr, lambda r: r['q'] > 0.5 and not r['switch']))} | {len(cc)} | {pct(frac(cc, lambda r: r['switch']), 1)} |")
    pos = [r for r in rows if r["s"] > 0]; cp = [r for r in ctrl if r["s"] > 0]
    L.append(f"| **s>0 toplam** | {len(pos)} | {np.median([r['r_pred'] for r in pos]):.4f} | {pct(frac(pos, lambda r: r['q'] > 0.5))} | "
             f"{pct(frac(pos, lambda r: r['switch']), 1)} | {pct(frac(pos, lambda r: r['q'] > 0.5 and not r['switch']))} | {len(cp)} | {pct(frac(cp, lambda r: r['switch']), 1)} |")
    return "\n".join(L)


def flats_table(v2flat):
    rows = v2flat["flat_rows"]
    L = ["| s | pencere | r tahmin / GT (medyan) | r>0.01 (%) | r>0.02 (%) | RBA düzleştirir (%) | LR reddetmiyor (%) | uyum kötü (%) | kanıt yok (%) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in sorted({r["s"] for r in rows}) + ["pos"]:
        rr = [r for r in rows if (r["s"] == s if s != "pos" else r["s"] > 0)]
        lab = "**s>0 toplam**" if s == "pos" else (f"{s:g}" if s > 0 else "0 (dönme)")
        L.append(f"| {lab} | {len(rr)} | {np.median([r['r_pred'] for r in rr]):.4f} / {np.median([r['r_gt'] for r in rr]):.4f} | "
                 f"{pct(frac(rr, lambda r: r['r_pred'] > 0.01))} | {pct(frac(rr, lambda r: r['r_pred'] > 0.02))} | {pct(frac(rr, lambda r: r['switch']), 1)} | "
                 f"{pct(frac(rr, lambda r: r['outcome'] == 'keep_lr'))} | {pct(frac(rr, lambda r: r['outcome'] == 'poor_fit'))} | {pct(frac(rr, lambda r: r['outcome'] == 'no_evidence'))} |")
    return "\n".join(L)


def ark_table(ark, variant="sq"):
    """ARKitScenes TV windows (a6b_arkit_eval.py json): relief of the TV region (full box face / eroded 7 % and 13 % of sqrt(area)) and of the room,
    base 3D call on the TV (r > 0.01) with the full and the eroded-13 % mask, whole-frame flatten rate of the frozen rule."""
    d = ark["summary"]["variants"][variant]
    L = [f"| s ({variant}) | pencere (sahne) | r TV: tam / iç %7 / iç %13 | r oda | TV 3B %, tam maske | TV 3B %, iç %13 [CI] | tüm kare düzleştirir % [CI] | çıktılar |", "|---|---|---|---|---|---|---|---|"]
    keys = [k for k in d if k.startswith("s") and k not in ("s>0.0",) and d[k]["n"]] + ["s>0.0"]
    for k in keys:
        t = d[k]
        if not t["n"]:
            continue
        lab = "s>0 toplam" if k == "s>0.0" else k[1:]
        oc = ", ".join(f"{o} {c}" for o, c in sorted(t["outcomes"].items(), key=lambda kv: -kv[1])[:4])
        L.append(f"| {lab} | {t['n']} ({t['n_scenes']}) | {t['r_mask_median']:.4f} / {t['r_e7_median']:.4f} / {t['r_e13_median']:.4f} | {t['r_out_median']:.3f} | {100 * t['p3d_base']:.0f} | "
                 f"{100 * t['p3d_e13']:.0f} [{100 * t['p3d_e13_ci'][0]:.0f}, {100 * t['p3d_e13_ci'][1]:.0f}] | {100 * t['switch']:.1f} [{100 * t['switch_ci'][0]:.1f}, {100 * t['switch_ci'][1]:.1f}] | {oc} |")
    return "\n".join(L)


def co3d_table(co3d):
    """CO3D flat categories (a6_flat_eval.py tum json on the co3d list): relief of the object region (CO3D depth mask) vs its GT relief, base 3D call, flatten rate."""
    rows = [r for r in co3d["rows"] if r["s"] > 0]
    cat = lambda r: r["src"].split("-")[1]
    L = ["| s | pencere | r tahmin / GT (medyan) | taban 3B % (q > 0.5) | düzleştirir % | RBA sonrası 3B % |", "|---|---|---|---|---|---|"]
    for s in sorted({r["s"] for r in rows}) + ["all"]:
        rr = [r for r in rows if (r["s"] == s if s != "all" else True)]
        if not rr:
            continue
        L.append(f"| {s if s != 'all' else 's>0'} | {len(rr)} | {np.median([r['r_pred'] for r in rr]):.4f} / {np.median([r['r_gt'] for r in rr]):.4f} | "
                 f"{pct(frac(rr, lambda r: r['q'] > 0.5))} | {pct(frac(rr, lambda r: r['switch']), 1)} | {pct(frac(rr, lambda r: r['q'] > 0.5 and not r['switch']))} |")
    L += ["", "| kategori | pencere | r tahmin / GT (medyan) | GT r <= 0.03 (%) | taban 3B % | düzleştirir % |", "|---|---|---|---|---|---|"]
    for c in sorted({cat(r) for r in rows}):
        rr = [r for r in rows if cat(r) == c]
        L.append(f"| {c} | {len(rr)} | {np.median([r['r_pred'] for r in rr]):.4f} / {np.median([r['r_gt'] for r in rr]):.4f} | {pct(frac(rr, lambda r: r['r_gt'] <= 0.03))} | "
                 f"{pct(frac(rr, lambda r: r['q'] > 0.5))} | {pct(frac(rr, lambda r: r['switch']), 1)} |")
    flat = [r for r in rows if r["r_gt"] <= 0.03]
    if flat:
        L += ["", f"GT rölyefi <= 0.03 olan (düze yakın nesne bölgesi) {len(flat)} pencere: taban 3B %{pct(frac(flat, lambda r: r['q'] > 0.5))}, düzleştirir %{pct(frac(flat, lambda r: r['switch']), 1)}."]
    return "\n".join(L)


def dvi_table(dvi):
    m = dvi["summary"]["modes"]
    L = ["| kip | çerçeve (sahne) | GT rölyef | taban r | taban r/GT [CI] | RBA r/GT [CI] | taban r>0.01 (%) | RBA r>0.01 (%) | RBA düzleştirir |",
         "|---|---|---|---|---|---|---|---|---|"]
    order = [("mono", "all", "tek görüntü"), ("stereo", "all", "stereo, hepsi"), ("stereo", "PaperOnTable", "stereo, PaperOnTable"),
             ("stereo", "PosterAndObject", "stereo, PosterAndObject"), ("stereo", "video", "stereo, video"),
             ("stereo", "video_monitor", "stereo, video_monitor"), ("multi", "all", "çoklu görüş (3 kare)")]
    for mode, cat, name in order:
        x = m.get(mode, {}).get(cat)
        if not x or not x["base"]["n"]:
            continue
        b = x["base"]
        ci = lambda d: f"{d['ratio_median']:.2f} [{d['ratio_median_ci'][0]:.2f}, {d['ratio_median_ci'][1]:.2f}]"
        has_fin = "final" in x and x["final"]["n"]
        fin = ci(x["final"]) if has_fin else "-"
        sw = f"{100 * x['switch']:.0f}% ({x['n_switch']})" if "switch" in x else "-"
        p01 = lambda d: f"{100 * d['p_r_above_0.01']:.0f}" if "p_r_above_0.01" in d else "-"
        L.append(f"| {name} | {b['n']} ({b['n_scenes']}) | {b['gt_median']:.4f} | {b['relief_median']:.4f} | {ci(b)} | {fin} | {p01(b)} | "
                 f"{p01(x['final']) if has_fin else '-'} | {sw} |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntex"); ap.add_argument("--v2flat"); ap.add_argument("--dvi"); ap.add_argument("--ark"); ap.add_argument("--co3d")
    a = ap.parse_args()
    v2 = json.load(open(a.v2flat)) if a.v2flat else None
    if a.ntex and v2:
        nt = json.load(open(a.ntex))
        print("### Rapor tablosu 1-2\n" + compact_table(nt, v2) + "\n")
        print("### Zeminler\n" + floors_table(nt, v2) + "\n")
    if v2:
        print("### Yakın-düz OOD v2\n" + flats_table(v2) + "\n")
    if a.dvi:
        print("### 3DVI\n" + dvi_table(json.load(open(a.dvi))) + "\n")
    if a.ark:
        ark = json.load(open(a.ark))
        for v in ark["summary"]["variants"]:
            print(f"### ARKitScenes {v}\n" + ark_table(ark, v) + "\n")
    if a.co3d:
        print("### CO3D\n" + co3d_table(json.load(open(a.co3d))) + "\n")
