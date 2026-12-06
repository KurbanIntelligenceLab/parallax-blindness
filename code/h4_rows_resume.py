"""Crash-safe version of `h4_cams.py rows` (same rows, same code path: h4_cams.window_row). Nothing already computed is lost or redone.

h4_cams.py rows opens its output with "w" and buffers, so a job killed by the time limit loses the buffered rows and a re-run
overwrites the file. This runner instead
  * appends one row per switched window and flushes (+ fsync every 50 rows) at once, so a kill loses at most the window in flight;
  * keeps a sidecar OUT.seen with the basename of every file already looked at (switched or not), so a re-run skips them;
  * on start, drops a torn last line (a partial write at the kill) from both files;
  * can restrict the work to the sample list (--only: file with one basename per line, e.g. $S/h4/<m>/files_rn.txt).
Same shard rule as h4_cams.py (sorted glob, [shard::n_shards]), so the shards of a re-run hold the same files as before.
Usage: h4_rows_resume.py --dec_dir D --full_dir F --glob G --out rows.jsonl --shard i --n_shards n [--only list.txt]"""
import argparse, glob, json, os
import numpy as np


def _read_clean(path):
    """Lines of a file that end in a newline; truncates a torn last line in place. Missing file -> []."""
    if not os.path.exists(path):
        return []
    data = open(path, "rb").read()
    cut = data.rfind(b"\n") + 1
    if cut != len(data):
        with open(path, "r+b") as f:
            f.truncate(cut)
    return data[:cut].decode().splitlines()


def done_set(out):
    seen = {l.strip() for l in _read_clean(out + ".seen") if l.strip()}
    for l in _read_clean(out):
        try:
            seen.add(json.loads(l)["file"])
        except Exception:
            raise SystemExit(f"corrupt row in {out}: {l[:80]!r}")
    return seen


def run(a, window_row):
    files = sorted(glob.glob(os.path.join(a.full_dir, a.glob)))
    if a.only:
        keep = {os.path.basename(l.strip()) for l in open(a.only) if l.strip()}
        files = [f for f in files if os.path.basename(f) in keep]
    files = files[a.shard::a.n_shards]
    seen = done_set(a.out)
    todo = [f for f in files if os.path.basename(f) not in seen]
    print(f"[h4_rows_resume] shard {a.shard}/{a.n_shards}: {len(files)} files, {len(files) - len(todo)} done, {len(todo)} to do", flush=True)
    fo_rows, fo_seen = open(a.out, "a"), open(a.out + ".seen", "a")
    n_new = 0
    for i, fo in enumerate(todo):
        b = os.path.basename(fo)
        zo = np.load(fo, allow_pickle=True)
        if int(zo.get("rba_fullseq", 0)) == 1:
            z = np.load(os.path.join(a.dec_dir, b), allow_pickle=True)
            meta = json.load(open(os.path.join(str(z["seq_dir"]).rstrip("/"), "meta.json")))
            fo_rows.write(json.dumps(window_row(z, zo, b, meta)) + "\n"); fo_rows.flush(); n_new += 1
        fo_seen.write(b + "\n"); fo_seen.flush()
        if i % 50 == 49:
            os.fsync(fo_rows.fileno()); os.fsync(fo_seen.fileno())
            print(f"[h4_rows_resume] shard {a.shard}: {i + 1}/{len(todo)} files, {n_new} new rows", flush=True)
    fo_rows.close(); fo_seen.close()
    print(f"[h4_rows_resume] DONE shard {a.shard}/{a.n_shards}: {n_new} new rows -> {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dec_dir", required=True); ap.add_argument("--full_dir", required=True); ap.add_argument("--glob", default="*.npz")
    ap.add_argument("--out", required=True); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    import h4_cams                                       # imported here so the unit test can pass a stub
    run(a, h4_cams.window_row)


if __name__ == "__main__":
    main()
