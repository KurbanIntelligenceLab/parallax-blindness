"""E2M: run the frozen harness (harness_report.py) on parts of a list in parallel and merge the per-window rows.

harness_report.f1_table computes every window independently (q = relief(1/pred) / relief(1/GT scene) on the central mask, and the
scene's GT relief), and the frozen glue (e2_eval.join) reads only the report's f1_<set>_rows and f1_<set>_relief. On a slow
filesystem one harness process per model takes hours, so the list is split into consecutive parts, the unchanged harness runs once
per part (same flags, same set name), and this script merges the parts' rows and relief (deep union item -> s -> class). The
report's bootstrap summaries are per part and are not used by the glue; the merged report keeps only rows, relief and provenance.
Unit test (before any six-model read): split + harness + merge on VGGT's E2 base outputs must reproduce report_e2_vggt.json's
f1_e2_rows and f1_e2_relief exactly.

Usage: e2m_harness_merge.py split LIST K OUTDIR            -> OUTDIR/part_00.txt ...
       e2m_harness_merge.py merge --set e2 --out R.json P1.json P2.json ...
       e2m_harness_merge.py check --set e2 MERGED.json REFERENCE.json"""
import argparse, json, os, sys


def split(a):
    L = [l.strip() for l in open(a.list) if l.strip()]
    os.makedirs(a.outdir, exist_ok=True)
    k = a.k; n = len(L); b = [round(i * n / k) for i in range(k + 1)]
    for i in range(k):
        open(os.path.join(a.outdir, f"part_{i:02d}.txt"), "w").write("".join(x + "\n" for x in L[b[i]:b[i + 1]]))
    print(f"[split] {n} sequences -> {k} parts of {min(b[i + 1] - b[i] for i in range(k))}-{max(b[i + 1] - b[i] for i in range(k))}")


def merge(a):
    rows, rel, prov = {}, {}, []
    for p in a.parts:
        R = json.load(open(p))
        r, e = R.get(f"f1_{a.set}_rows", {}), R.get(f"f1_{a.set}_relief", {})
        n = 0
        for it, d in r.items():
            for s, cl in d.items():
                for c, q in cl.items():
                    tgt = rows.setdefault(it, {}).setdefault(s, {})
                    if c in tgt:
                        raise SystemExit(f"duplicate window {it} {s} {c} in {p}")
                    tgt[c] = q; n += 1
        for it, d in e.items():
            for s, v in d.items():
                old = rel.setdefault(it, {}).get(s)
                if old is not None and old != v:
                    raise SystemExit(f"relief mismatch {it} {s}: {old} vs {v}")
                rel[it][s] = v
        prov.append(dict(part=p, windows=n))
    out = {f"f1_{a.set}_rows": rows, f"f1_{a.set}_relief": rel,
           "merged_from": prov, "n_windows": sum(x["windows"] for x in prov),
           "note": "rows / relief of the frozen harness run per list part (e2m_harness_merge.py); bootstrap summaries not merged"}
    json.dump(out, open(a.out, "w"))
    print(f"[merge] {len(a.parts)} parts, {out['n_windows']} windows, {len(rows)} items -> {a.out}")


def check(a):
    M, Rf = json.load(open(a.merged)), json.load(open(a.reference))
    ok = M[f"f1_{a.set}_rows"] == Rf[f"f1_{a.set}_rows"] and M[f"f1_{a.set}_relief"] == Rf[f"f1_{a.set}_relief"]
    print(f"[check] rows equal {M[f'f1_{a.set}_rows'] == Rf[f'f1_{a.set}_rows']}, relief equal "
          f"{M[f'f1_{a.set}_relief'] == Rf[f'f1_{a.set}_relief']}; windows {M['n_windows']}; PASS={ok}")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="mode", required=True)
    s = sp.add_parser("split"); s.add_argument("list"); s.add_argument("k", type=int); s.add_argument("outdir")
    m = sp.add_parser("merge"); m.add_argument("--set", default="e2"); m.add_argument("--out", required=True); m.add_argument("parts", nargs="+")
    c = sp.add_parser("check"); c.add_argument("--set", default="e2"); c.add_argument("merged"); c.add_argument("reference")
    a = ap.parse_args()
    {"split": split, "merge": merge, "check": check}[a.mode](a)


if __name__ == "__main__":
    main()
