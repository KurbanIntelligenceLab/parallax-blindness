"""R12: the S7 'ref' fit (rba_oracle.py fit: refine_ba on all of RAFT's saved points, frozen rule) per sequence, as a small JSON
{seq_dir: {switch, gate, lr0, lrm, rmax}} for the check RAFT-on-all-points vs RAFT-on-the-LK-common-points.
Usage: r12_s7ref.py FIT.jsonl OUT.json"""
import json, sys

out = {}
for l in open(sys.argv[1]):
    j = json.loads(l); r = j.get("var", {}).get("ref")
    if r and r.get("ok"):
        out[j["seq_dir"].rstrip("/")] = {k: r.get(k) for k in ("switch", "gate", "lr0", "lrm", "rmax")}
json.dump(out, open(sys.argv[2], "w"))
print(f"[r12_s7ref] {len(out)} sequences -> {sys.argv[2]}")
