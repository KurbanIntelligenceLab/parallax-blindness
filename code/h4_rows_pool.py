"""One process, one import, N shards: imports h4_cams (torch, cv2, scipy through refine_ba: ~2.5 s locally, hours on a congested
Quartz filesystem when 8 processes read the same files at once) a single time, then forks one child per shard.
Each child runs h4_rows_resume.run (crash-safe, resumable) on its shard, with its own log file. Same rows as h4_rows_resume.py.
Usage: h4_rows_pool.py --dec_dir D --full_dir F --glob G --out_prefix P --n_shards N [--only list.txt] [--log_prefix L]
Shard i writes P_<ii>.jsonl (+ .seen), log L_<i>.log."""
import argparse, os, sys
import h4_cams                                                    # the one import
import h4_rows_resume as RR


def child(a, i):
    sys.stdout = sys.stderr = open(f"{a.log_prefix}_{i}.log", "a", buffering=1)
    a.shard = i; a.out = f"{a.out_prefix}_{i:02d}.jsonl"
    RR.run(a, h4_cams.window_row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dec_dir", required=True); ap.add_argument("--full_dir", required=True); ap.add_argument("--glob", default="*.npz")
    ap.add_argument("--out_prefix", required=True); ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--only", default=None); ap.add_argument("--log_prefix", default=None)
    a = ap.parse_args()
    a.log_prefix = a.log_prefix or a.out_prefix
    pids = {}
    for i in range(a.n_shards):
        pid = os.fork()
        if pid == 0:
            rc = 0
            try:
                child(a, i)
            except BaseException as e:                              # a failed shard must show in the exit code, not vanish
                print(f"[h4_rows_pool] shard {i} FAILED: {e!r}", file=sys.__stderr__, flush=True); rc = 1
            os._exit(rc)
        pids[pid] = i
    bad = 0
    for _ in range(a.n_shards):
        pid, st = os.wait()
        if st != 0:
            bad += 1; print(f"[h4_rows_pool] shard {pids[pid]} exit status {st}", flush=True)
    print(f"[h4_rows_pool] all shards finished, failed {bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
