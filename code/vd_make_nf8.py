"""V1: subset file and copy list for the 8-frame twins that E3 produced (e3_window.py traj, nf = 7).

Reads the E3 subset (4-frame pairs, subset.json) and the E3 8-frame generation index (index_nf8.jsonl; ok = the twin exists), and writes
  subset_nf8.json  the same pair records for the pairs whose 8-frame twin exists, with 'rn' / 'raw' pointing to DEST (a copy under the
                   project area; E3's originals are on /N/scratch, which is purged after 30 days)
  copy_list.txt    the relative directories to rsync from SRC (the E3 stim/nf8 root) to DEST (processed copies only: what the models read)
Pairs without an 8-frame twin are listed in the JSON under 'missing' (E3: 858 of 1,250 exist, mostly large s).
Usage: python vd_make_nf8.py --subset subset.json --index index_nf8.jsonl --src SRC --dest DEST --out_dir D
"""
import argparse, json, os


def build(subset, index_rows, src, dest):
    by = {r["pid"]: r for r in index_rows}
    pairs, missing = [], []
    for p in subset["pairs"]:
        r = by.get(p["pid"])
        if r is None or not r.get("ok"):
            missing.append(p["pid"]); continue
        q = dict(p)
        q["rn"] = {c: r["rn"][c].replace(src, dest, 1) for c in ("scene", "print")}
        q["raw"] = {c: r["raw"][c].replace(src, dest, 1) for c in ("scene", "print")}
        q["nf"] = 8
        pairs.append(q)
    copy = sorted({os.path.relpath(r["rn"][c], src) for p in pairs for r in [by[p["pid"]]] for c in ("scene", "print")})
    return {"nf": 8, "n_pairs": len(pairs), "pairs": pairs, "missing": missing}, copy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True); ap.add_argument("--index", required=True)
    ap.add_argument("--src", required=True); ap.add_argument("--dest", required=True); ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    subset = json.load(open(a.subset)); rows = [json.loads(l) for l in open(a.index) if l.strip()]
    sub8, copy = build(subset, rows, a.src.rstrip("/"), a.dest.rstrip("/"))
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(sub8, open(os.path.join(a.out_dir, "subset_nf8.json"), "w"))
    open(os.path.join(a.out_dir, "copy_list.txt"), "w").write("\n".join(copy) + "\n")
    print(f"pairs {sub8['n_pairs']} missing {len(sub8['missing'])} dirs to copy {len(copy)}")


if __name__ == "__main__":
    main()
