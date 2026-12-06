"""Markdown tables of the F8 report (ops/reports/F8_fullseq.md) from the F8 result files, so every number in the report can be
regenerated: regression JSONs (rba_fullseq.py regress), summaries (f8_eval.py summary), G2.c files (f8_g2c.py).
Usage: f8_report_tables.py --regress_dir D --ood summary_ood.json --a6 summary_a6.json --g2c G2C_DIR > tables.md
"""
import argparse, glob, json, os
import numpy as np


def f(x, d=3):
    return "–" if x is None or (isinstance(x, float) and x != x) else f"{x:.{d}f}"


def gx(x):
    """3 decimals, or none for exploded values (the relief_depth clamp)."""
    return "–" if x is None or (isinstance(x, float) and x != x) else (f"{x:.3f}" if abs(x) < 100 else f"{x:.0f}")


def pdiff(e, d=3, scale=1.0):
    """'base → out, Δ [lo, hi]' of a boot_paired result."""
    if not e or not e.get("n"):
        return "–"
    s = scale
    return f"{f(e['base'] * s, d)} → {f(e['out'] * s, d)}, Δ {e['diff'] * s:+.{d}f} [{e['ci'][0] * s:+.{d}f}, {e['ci'][1] * s:+.{d}f}]"


def regress_table(d):
    out = ["| set | files | switched (rba_fullseq) | switched (rba_apply) | decision mismatch | frame-0 mismatch | frames 1.. changed | missing |",
           "|---|---|---|---|---|---|---|---|"]
    for tag in ("dev", "test"):
        J = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, f"{tag}_*.json")))]
        if not J:
            continue
        s = lambda k: sum(len(j[k]) if isinstance(j[k], list) else j[k] for j in J)
        out.append(f"| {tag} ({len(J)} shards) | {s('n_files')} | {s('n_switch_mine')} | {s('n_switch_apply')} | {s('mismatch_decision')} | "
                   f"{s('mismatch_frame0')} | {s('mismatch_rest')} | {s('missing')} |")
    return "\n".join(out)


def ood_tables(S):
    L = []
    names = {"oodtum": "TUM", "oodeth": "ETH3D", "oodtum_raw": "TUM ham", "oodeth_raw": "ETH3D ham"}
    L.append("### Kamera hatası, kuralın ateşlediği öğeler (model → RBA, eşli fark, sahne kümesi CI)\n")
    L.append("| set | sınıf | n (küme) | dönme hatası, ° | öteleme yönü hatası, ° | odak hatası, % |")
    L.append("|---|---|---|---|---|---|")
    for st in ("oodtum", "oodeth", "oodtum_raw", "oodeth_raw"):
        if st not in S["sets"]:
            continue
        G = S["sets"][st]["groups"]
        for g in ("print_s>0", "scene_s>0"):
            e = G.get(g, {})
            r = e.get("rot_switched")
            if not r or not r.get("n"):
                L.append(f"| {names[st]} | {g} | 0 | – | – | – |"); continue
            L.append(f"| {names[st]} | {g} | {r['n']} ({r['n_clusters']}) | {pdiff(r, 2)} | {pdiff(e.get('tdir_switched'), 1)} | "
                     f"{pdiff(e.get('ferr_switched'), 1, 100)} |")
    L.append("\n### Posterler, s düzeyine göre (ateşlenenler; işlenmiş kopya)\n")
    L.append("| set | s | n ateşlenen / n | dönme, ° model → RBA | öteleme yönü, ° model → RBA | ortanca öteleme yönü, ° model → RBA |")
    L.append("|---|---|---|---|---|---|")
    for st in ("oodtum", "oodeth"):
        G = S["sets"].get(st, {}).get("groups", {})
        for g in sorted((k for k in G if k.startswith("print_s=")), key=lambda k: float(k.split("=")[1])):
            e = G[g]; r, t = e.get("rot_switched"), e.get("tdir_switched")
            if not r or not r.get("n") or not t or not t.get("n"):
                continue
            L.append(f"| {names[st]} | {g.split('=')[1]} | {e['n_switch']} / {e['n']} | {f(r['base'], 2)} → {f(r['out'], 2)} | "
                     f"{f(t['base'], 1)} → {f(t['out'], 1)} | {f(t['base_median'], 1)} → {f(t['out_median'], 1)} |")
    L.append("\n### Kare başına P(3D) (q_k > 0.5), taban → çıktı\n")
    L.append("| set | grup | n | kare 0 | kare 1 | kare 2 | kare 3 | ateşlenenlerde taban (k0..k3) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for st in ("oodtum", "oodeth", "oodtum_raw", "oodeth_raw"):
        G = S["sets"].get(st, {}).get("groups", {})
        for g in ("print_s>=0.04", "print_s>0", "scene_s>0"):
            e = G.get(g)
            if not e or "p3d_frames" not in e:
                continue
            b, o = e["p3d_frames"]["base"], e["p3d_frames"]["out"]
            cells = " | ".join(f"{f(x, 2)} → {f(y, 2)}" for x, y in zip(b, o))
            sb = " / ".join(f(x, 2) for x in e["p3d_frames_switched_base"])
            L.append(f"| {names[st]} | {g} | {e['n']} | {cells} | {sb} |")
    L.append("\n### AbsRel ve δ < 1.25, tüm kareler (dizi başına tek medyan ölçek)\n")
    L.append("| set | grup | n | AbsRel, hepsi | AbsRel, ateşlenenler | δ<1.25, ateşlenenler | ortanca-piksel AbsRel, ateşlenenler | kırpılmış pikselli ateşlenen | ateşlenenlerde AbsRel kare 0..3 (taban → çıktı) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for st in ("oodtum", "oodeth", "oodtum_raw", "oodeth_raw"):
        G = S["sets"].get(st, {}).get("groups", {})
        for g in ("print_s>0", "scene_s>0"):
            e = G.get(g)
            if not e:
                continue
            fr = e.get("absrel_frames_switched")
            frs = " / ".join(f"{f(x, 3)}→{f(y, 3)}" for x, y in zip(fr["base"], fr["out"])) if fr else "–"
            L.append(f"| {names[st]} | {g} | {e['n']} | {pdiff(e.get('absrel_all'), 4)} | {pdiff(e.get('absrel_all_switched'), 3)} | "
                     f"{pdiff(e.get('d125_all_switched'), 3)} | {pdiff(e.get('absrel_med_all_switched'), 3)} | {e.get('switched_with_clamp')} | {frs} |")
    L.append("\n### Tanı (ateşlenen diziler)\n")
    L.append("| set | n | çıktı ortanca hata px (medyan / p90) | maliyet/artık çıktı / kayıtlı | ortak yeniden uyum: dönme farkı p90, ° | öteleme yönü farkı medyan, ° | odak farkı medyan |% | kamera ışını düzlemi ıskalayan piksel | model kamerası kalan kare |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for st in ("oodtum", "oodeth", "oodtum_raw", "oodeth_raw"):
        d = S["sets"].get(st, {}).get("diag")
        if not d:
            continue
        L.append(f"| {names[st]} | {S['sets'][st]['n_switch']} | {f(d['med_px_median'], 2)} / {f(d['med_px_p90'], 2)} | {f(d['cost_out_median'], 3)} / "
                 f"{f(d['cost_saved_median'], 3)} | {f(d['refit_rot_p90'], 2)} | {f(d['refit_tdir_median'], 1)} | {f(100 * d['refit_dfs_median_abs'], 2)} | "
                 f"{d['n_miss_total']} | {d['model_kept_frames']} |")
    return "\n".join(L)


def a6_tables(S):
    L = []
    L.append("### TUM zeminler (s > 0)\n")
    L.append("| set | n | ateşleyen | AbsRel 4 kare, hepsi | AbsRel, ateşlenen | δ<1.25, ateşlenen | dönme °, ateşlenen | öteleme yönü °, ateşlenen | dönme / öteleme yönü °, hepsi | odak %, ateşlenen |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for st in ("ntex_rn", "ntex_raw"):
        e = S["sets"].get(st, {}).get("groups", {}).get("s>0")
        if not e:
            continue
        ra, ta = e.get("rot_all", {}), e.get("tdir_all", {})
        L.append(f"| {st} | {e['n']} | {e['n_switch']} ({100 * e['n_switch'] / e['n']:.1f} %) | {pdiff(e.get('absrel_all'), 4)} | {pdiff(e.get('absrel_all_switched'), 4)} | "
                 f"{pdiff(e.get('d125_all_switched'), 3)} | {pdiff(e.get('rot_switched'), 2)} | {pdiff(e.get('tdir_switched'), 1)} | "
                 f"{f(ra.get('base'), 2)} → {f(ra.get('out'), 2)} / {f(ta.get('base'), 1)} → {f(ta.get('out'), 1)} | {pdiff(e.get('ferr_switched'), 1, 100)} |")
        L.append(f"|  | sonuçlar | {e['outcomes']} | kırpılmış pikselli ateşlenen: {e.get('switched_with_clamp')} | ortanca-piksel AbsRel ateşlenen: {pdiff(e.get('absrel_med_all_switched'), 4)} | | | | | |")
    L.append("\n### 3DVI (0. kare; stereo kamera GT: R = I, öteleme −x)\n")
    L.append("| set | grup | n | ateşleyen | δ<1.25 kırpma, hepsi | δ<1.25 kırpma, ateşlenen | δ<1.25 maske, ateşlenen | AbsRel kırpma ateşlenen: ortalama / ortanca-piksel / kırpılmışsız | kırpılmış pikselli | kabartma/GT ortanca | dönme °, ateşlenen | öteleme yönü °, ateşlenen |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for st in ("dvi_stereo", "dvi_multi"):
        for g, e in S["sets"].get(st, {}).get("groups", {}).items():
            rr = e.get("relief_ratio_median") or [None, None]
            L.append(f"| {st} | {g} | {e['n']} | {e['n_switch']} ({100 * e['n_switch'] / max(e['n'], 1):.1f} %) | {pdiff(e.get('d125_crop'), 3)} | "
                     f"{pdiff(e.get('d125_crop_switched'), 3)} | {pdiff(e.get('d125_mask_switched'), 3)} | "
                     f"{gx((e.get('absrel_crop_switched') or {}).get('base'))} → {gx((e.get('absrel_crop_switched') or {}).get('out'))} / "
                     f"{gx((e.get('absrel_med_crop_switched') or {}).get('base'))} → {gx((e.get('absrel_med_crop_switched') or {}).get('out'))} / "
                     f"{gx((e.get('absrel_noclamp_crop_switched') or {}).get('base'))} → {gx((e.get('absrel_noclamp_crop_switched') or {}).get('out'))} | "
                     f"{e.get('switched_with_clamp')} | {f(rr[0], 2)} → {f(rr[1], 2)} | {pdiff(e.get('rot_switched'), 2)} | {pdiff(e.get('tdir_switched'), 1)} |")
    return "\n".join(L)


def g2c_tables(d):
    L = []
    base = json.load(open(os.path.join(d, "base_native_eth3d.json")))["summary"]
    L.append(f"Yeniden üretim (yerli 518×350, eval_nonreg çağrısı): AbsRel {base['pi3_kf5/depth_absrel']['mean']:.5f} (G2.c 0.05254), "
             f"depthcam ICP Overall {base['pi3_kf5/depthcam_icp_overall']['mean']:.5f} (G2.c 0.28796).\n")
    c = json.load(open(os.path.join(d, "compare.json")))
    L.append("| ölçüt | taban | RBA-select (tam dizi) | fark [CI] | değişen sahne |")
    L.append("|---|---|---|---|---|")
    for k, v in c["metrics"].items():
        L.append(f"| {k} | {v['base']:.5f} | {v['rba']:.5f} | {v['diff']:+.6f} [{v['ci'][0]:+.6f}, {v['ci'][1]:+.6f}] | {v['changed_scenes']} |")
    L.append(f"\nAteşlenen sahneler: {c['switched']}; sonuçlar: {c['outcomes']}")
    rows = json.load(open(os.path.join(d, "rba_eval.json")))["rows"]
    L.append("\n| sahne | kare | sonuç | kapı | LR0 | en büyük bölge kazancı | en büyük dönme artığı, px | ortanca uyum, px |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(f"| {r['scene']} | {r['n_frames']} | {r['outcome']} | {r.get('gate')} | {f(r.get('lr0'), 0)} | {f(r.get('rmax'), 2)} | {f(r.get('rot'), 2)} | {f(r.get('fit'), 2)} |")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regress_dir"); ap.add_argument("--ood"); ap.add_argument("--a6"); ap.add_argument("--g2c")
    a = ap.parse_args()
    if a.regress_dir:
        print("## Regresyon\n"); print(regress_table(a.regress_dir)); print()
    if a.ood:
        print("## OOD v2\n"); print(ood_tables(json.load(open(a.ood)))); print()
    if a.g2c:
        print("## G2.c\n"); print(g2c_tables(a.g2c)); print()
    if a.a6:
        print("## A6 setleri\n"); print(a6_tables(json.load(open(a.a6)))); print()
