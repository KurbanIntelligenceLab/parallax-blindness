"""h4_rows_pool.py end to end on synthetic windows: the shard files together equal h4_cams.rows output; a re-run adds nothing."""
import json, os, subprocess, sys, tempfile
import h4_cams as H
from test_h4_rows_resume import setup, args


def test_pool_equals_original():
    with tempfile.TemporaryDirectory() as tmp:
        setup(tmp)
        ref = os.path.join(tmp, "ref.jsonl"); H.rows(args(tmp, ref))
        want = sorted(json.loads(l)["file"] for l in open(ref))
        cmd = [sys.executable, os.path.join(os.path.dirname(__file__), "h4_rows_pool.py"), "--dec_dir", os.path.join(tmp, "dec"),
               "--full_dir", os.path.join(tmp, "full"), "--out_prefix", os.path.join(tmp, "p"), "--n_shards", "3"]
        for _ in range(2):                                              # second run = resume, must change nothing
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=os.path.dirname(__file__))
            assert r.returncode == 0, r.stdout + r.stderr
            got = [json.loads(l) for i in range(3) for l in open(os.path.join(tmp, f"p_{i:02d}.jsonl"))]
            assert sorted(g["file"] for g in got) == want
        ref_rows = {json.loads(l)["file"]: json.loads(l) for l in open(ref)}
        assert all(g == ref_rows[g["file"]] for g in got)
