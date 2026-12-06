"""F9: Turkish markdown tables for ops/reports/F9_fitcheck.md from ops/reports/F9_data/{dev,test,secondary}.json.

Usage: python f9_report_tables.py [--dev] [--test] [--secondary]   (prints markdown; nothing is written)"""
import argparse, json, os

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ops", "reports", "F9_data")


def pct(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}"


def dev_table():
    d = json.load(open(os.path.join(D, "dev.json")))
    f = d["frozen"]
    print("| kural | baskı P(3B) s ≥ 0.04 | sahne düşüşü havuz / en kötü | s = 0 sahne | açılan / kapanan kapı | fazladan düzleşen | s = 0.32'de uyum kötü % (baskı / sahne) | kabul |")
    print("|---|---|---|---|---|---|---|---|")
    fz = d["rows"][0]
    print(f"| dondurulmuş | {f['print_hi']:.3f} | {f['scene_drop_pooled']:.4f} / {f['scene_drop_worst']:.4f} | {f['s0_scene_flat']} | – | – | "
          f"{pct(_poor(d, None, 'print'))} / {pct(_poor(d, None, 'scene'))} | – |")
    for r in d["rows"]:
        print(f"| c = {r['c']:g} | {r['print_hi']:.3f} | {r['scene_drop_pooled']:.4f} / {r['scene_drop_worst']:.4f} | {r['s0_scene_flat']} | +{r['opened']} / −{r['closed']} | +{r['only_f9']} | "
              f"{pct(r['abstain']['print']['0.32']['poor_fit'])} / {pct(r['abstain']['scene']['0.32']['poor_fit'])} | {'evet' if r['admissible'] else 'hayır'} |")


def _poor(d, row, cls):
    return d["frozen_abstain"][cls]["0.32"]["poor_fit"]


def test_tables():
    t = json.load(open(os.path.join(D, "test.json")))
    for st, v in t["sets"].items():
        e = v["eval"]
        print(f"\n**{st}** (n = {v['n']}); hücre = P(3B) taban → dondurulmuş → F9\n")
        print("| s | baskı | sahne (GT rölyefi ≥ 0.02) |")
        print("|---|---|---|")
        for s in e["base"]["per_s"]:
            b, fz, f9 = e["base"]["per_s"][s], e["frozen"]["per_s"][s], e["f9"]["per_s"][s]
            if b["print"] is None or b["scene"] is None:
                continue
            print(f"| {s} | {b['print']:.2f} → {fz['print']:.2f} → {f9['print']:.2f} | {b['scene']:.3f} → {fz['scene']:.3f} → {f9['scene']:.3f} |")
        print(f"| baskı s ≥ 0.04 havuz | {e['base']['print_hi']:.3f} → {e['frozen']['print_hi']:.3f} → {e['f9']['print_hi']:.3f} | sahne düşüşü (s > 0 havuz): {e['frozen']['scene_drop_pooled']:.4f} → {e['f9']['scene_drop_pooled']:.4f} |")
        print()
        for nm, dd in v["paired"].items():
            h, b = dd["f9-frozen"], dd["f9-base"]
            print(f"- {nm}: F9 − dondurulmuş {h['diff']:+.4f} [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}]; F9 − taban {b['diff']:+.4f} [{b['ci'][0]:+.4f}, {b['ci'][1]:+.4f}] (n {h['n']}, küme {h['n_clusters']})")
        g, sw = v["gates"], v["switched"]
        print(f"- kapılar: dondurulmuş {g['open_frozen']}, F9 {g['open_f9']} (açılan {g['opened']}, kapanan {g['closed']}); fazladan düzleşen F9 {sw['only_f9']}, yalnız dondurulmuş {sw['only_frozen']}")
        for cls in ("print", "scene"):
            row = []
            for s in ("0.04", "0.08", "0.16", "0.32"):
                a, b = v["abstain_frozen"][cls].get(s), v["abstain_f9"][cls].get(s)
                if a and b:
                    row.append(f"s={s}: uyum kötü {100*a['poor_fit']:.1f} → {100*b['poor_fit']:.1f}, kanıt yok {100*a['no_evidence']:.1f} → {100*b['no_evidence']:.1f}")
            print(f"- çekimser % ({'baskı' if cls == 'print' else 'sahne'}), dondurulmuş → F9: " + "; ".join(row))
    if "rotctrl" in t:
        print("\n**rotctrl** (dönme kontrolü): " + "; ".join(f"{k}: dondurulmuş {v['frozen']}, F9 {v['f9']} / {v['n']}" for k, v in t["rotctrl"].items()))


def secondary_tables():
    s = json.load(open(os.path.join(D, "secondary.json")))
    print("| küme (s > 0) | dondurulmuş düzleşen | F9 (c = 0) | c = 0.02 | c = 0.05 | uyum kötü %: dondurulmuş → c 0 → c 0.02 → c 0.05 |")
    print("|---|---|---|---|---|---|")
    for name in ("ntex_rn", "ntex_raw", "ark_sq", "ark_ns", "co3d"):
        r = s[name]
        n_pos = r["frozen_outcomes"]["open"] + r["frozen_outcomes"]["poor_fit"] + r["frozen_outcomes"]["no_evidence"]
        pf = " → ".join(f"{100 * r[k]['outcomes']['poor_fit'] / n_pos:.1f}" if k != "frozen" else f"{100 * r['frozen_outcomes']['poor_fit'] / n_pos:.1f}" for k in ("frozen", "c0", "c0.02", "c0.05"))
        print(f"| {name} (n {n_pos}) | {r['frozen_flat']} | {r['c0']['flat']} | {r['c0.02']['flat']} | {r['c0.05']['flat']} | {pf} |")
    for name in ("ark_sq", "ark_ns"):
        r = s[name]
        print(f"\n{name}: uyum kötü % ve düzleşen %, dondurulmuş / c 0 / c 0.02 / c 0.05")
        for lv in ("0.04", "0.08", "0.16", "0.32"):
            fb = r["frozen_by_s"][lv]
            print(f"- s = {lv}: uyum kötü {100*fb['poor_fit']:.1f} / {100*r['c0']['by_s'][lv]['poor_fit']:.1f} / {100*r['c0.02']['by_s'][lv]['poor_fit']:.1f} / {100*r['c0.05']['by_s'][lv]['poor_fit']:.1f}; "
                  f"düzleşen {100*fb['flat']:.2f} / {100*r['c0']['by_s'][lv]['flat']:.2f} / {100*r['c0.02']['by_s'][lv]['flat']:.2f} / {100*r['c0.05']['by_s'][lv]['flat']:.2f}")
    print("\n3DVI (düzleşen kare, dondurulmuş / c 0 / c 0.02 / c 0.05): " + "; ".join(
        f"{g}: {sum(v[0] for v in s['3dvi'][g]['frozen'].values())} / " + " / ".join(str(sum(v[0] for v in s['3dvi'][g][f'c{c}'].values())) for c in ("0", "0.02", "0.05")) + f" (n {s['3dvi'][g]['n']})" for g in ("stereo", "multi")))
    g = s["g2c"]
    from collections import Counter
    print("G2.c (13 dizi): " + "; ".join(f"{k}: düzleşen {len(v['flat'])}, " + str(dict(Counter(v['outcomes'].values()))) for k, v in g.items() if k in ("frozen", "c0", "c0.02", "c0.05")))


def test_summary():
    t = json.load(open(os.path.join(D, "test.json")))
    names = {"oodtum": "TUM işlenmiş (birincil)", "oodeth": "ETH3D işlenmiş (birincil)", "oodtum_raw": "TUM ham", "oodeth_raw": "ETH3D ham"}
    print("| küme | baskı P(3B), s ≥ 0.04: taban → dondurulmuş → F9 | F9 − dondurulmuş [95% aralık] | sahne düşüşü, s > 0: dondurulmuş → F9 | sahne F9 − dondurulmuş [aralık] | fazladan düzleşen (yalnız dondurulmuş) | kapı açılan / kapanan |")
    print("|---|---|---|---|---|---|---|")
    for st in ("oodtum", "oodeth", "oodtum_raw", "oodeth_raw"):
        v = t["sets"][st]; e = v["eval"]; p_ = v["paired"]["prints_s>=0.04"]["f9-frozen"]; sc = v["paired"]["scenes_s>0"]["f9-frozen"]
        print(f"| {names[st]} | {e['base']['print_hi']:.3f} → {e['frozen']['print_hi']:.3f} → {e['f9']['print_hi']:.3f} | {p_['diff']:+.4f} [{p_['ci'][0]:+.4f}, {p_['ci'][1]:+.4f}] | "
              f"{e['frozen']['scene_drop_pooled']:.4f} → {e['f9']['scene_drop_pooled']:.4f} | {sc['diff']:+.4f} [{sc['ci'][0]:+.4f}, {sc['ci'][1]:+.4f}] | "
              f"{v['switched']['only_f9']} ({v['switched']['only_frozen']}) | {v['gates']['opened']} / {v['gates']['closed']} |")
    print()
    print("Uyum kötü ile çekimser % (dondurulmuş → F9), işlenmiş kümeler:")
    print("| küme, sınıf | s = 0.08 | s = 0.16 | s = 0.32 |")
    print("|---|---|---|---|")
    for st in ("oodtum", "oodeth"):
        v = t["sets"][st]
        for cls, nm in (("print", "baskı"), ("scene", "gerçek 3B sahne")):
            cells = []
            for s_ in ("0.08", "0.16", "0.32"):
                a, b = v["abstain_frozen"][cls][s_], v["abstain_f9"][cls][s_]
                cells.append(f"{100*a['poor_fit']:.1f} → {100*b['poor_fit']:.1f}")
            print(f"| {names[st].split(' ')[0]}, {nm} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true"); ap.add_argument("--test", action="store_true"); ap.add_argument("--secondary", action="store_true"); ap.add_argument("--test_summary", action="store_true")
    a = ap.parse_args()
    if a.dev:
        dev_table()
    if a.test:
        test_tables()
    if a.secondary:
        secondary_tables()
    if a.test_summary:
        test_summary()
