"""R2 eval: paired tests (pilot/src/compare_g2.py, the real script) of each R2 run vs base and vs v1d_s on OOD-real, plus G2.c and G2.d numbers.
usage: python3 r2_tables.py <out.json> [name=report_v3_vggt.json ...]  (models: base, v1d_s, then R2 runs)"""
import json, subprocess, sys, itertools
SRC = "<local_root>/pilot/src"
out = sys.argv[1]
rep = dict(a.split("=", 1) for a in sys.argv[2:])
runs = [k for k in rep if k not in ("base", "v1d_s")]
SETS = ["oodtum", "oodeth", "oodtum_raw", "oodeth_raw"]
CELLS = [("print", 0.08), ("print", 0.16), ("scene", 0.0), ("scene", 0.08), ("scene", 0.16)]

def cmp(b, f, st, cls, s):
    cmd = [sys.executable, "compare_g2.py", "--base", rep[b], "--ft", rep[f], "--set", st, "--s", str(s), "--cls", cls]
    if cls == "scene":
        cmd += ["--min_relief", "0.02"]
    return json.loads(subprocess.run(cmd, cwd=SRC, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])

res = {}
for st, (cls, s), r in itertools.product(SETS, CELLS, runs):
    for ref in ("base", "v1d_s"):
        res[f"{st}|{cls}|{s}|{r}|vs_{ref}"] = cmp(ref, r, st, cls, s)
    if r == runs[0]:
        res[f"{st}|{cls}|{s}|v1d_s|vs_base"] = cmp("base", "v1d_s", st, cls, s)
json.dump(res, open(out, "w"), indent=1)
print("n comparisons", len(res))
