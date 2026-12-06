"""Tests for h4_rows_resume.py: (1) rows equal the original h4_cams.rows output; (2) a run killed half-way (torn last line included)
and re-run gives the same final file as an uninterrupted run, without redoing finished files; (3) --only restricts the files."""
import argparse, json, os, tempfile
import numpy as np
import h4_cams as H
import h4_rows_resume as RR
from test_h4_cams import make


def setup(tmp, n=6):
    os.makedirs(os.path.join(tmp, "dec")); os.makedirs(os.path.join(tmp, "full"))
    rng = np.random.default_rng(3)
    names = []
    for i in range(n):
        b, meta = make(tmp, 0.04 + 0.02 * i, rng)
        os.replace(os.path.join(tmp, "dec_" + b), os.path.join(tmp, "dec", b))
        os.replace(os.path.join(tmp, "full_" + b), os.path.join(tmp, "full", b))
        names.append(b)
    # one unswitched window: must produce no row but must be marked seen
    b, _ = make(tmp, 0.3, rng)
    os.replace(os.path.join(tmp, "dec_" + b), os.path.join(tmp, "dec", b))
    np.savez(os.path.join(tmp, "full", b), rba_fullseq=0)
    os.remove(os.path.join(tmp, "full_" + b))
    return names + [b]


def args(tmp, out, **kw):
    d = dict(dec_dir=os.path.join(tmp, "dec"), full_dir=os.path.join(tmp, "full"), glob="*.npz", out=out, shard=0, n_shards=1, only=None)
    d.update(kw)
    return argparse.Namespace(**d)


def test_matches_original_and_resume():
    with tempfile.TemporaryDirectory() as tmp:
        names = setup(tmp)
        ref = os.path.join(tmp, "ref.jsonl")
        H.rows(args(tmp, ref))
        ref_rows = [json.loads(l) for l in open(ref)]
        assert len(ref_rows) == len(names) - 1
        full = os.path.join(tmp, "full.jsonl")
        RR.run(args(tmp, full), H.window_row)
        assert [json.loads(l) for l in open(full)] == ref_rows
        # killed run: first 3 files done, then a torn partial row, then resume
        part = os.path.join(tmp, "part.jsonl")
        calls = []
        def stub(z, zo, b, meta):
            calls.append(b); return H.window_row(z, zo, b, meta)
        files = sorted(os.listdir(os.path.join(tmp, "full")))
        keep = os.path.join(tmp, "first3.txt"); open(keep, "w").write("\n".join(files[:3]))
        RR.run(args(tmp, part, only=keep), stub)
        assert len(calls) <= 3
        with open(part, "a") as f:
            f.write('{"file": "torn')                                   # partial write at the kill
        calls.clear()
        RR.run(args(tmp, part), stub)
        assert [json.loads(l) for l in open(part)] == ref_rows
        assert not set(calls) & set(files[:3]), calls                  # finished files were not redone
        calls.clear()
        RR.run(args(tmp, part), stub)                                   # a third run does nothing
        assert calls == [] and [json.loads(l) for l in open(part)] == ref_rows


def test_shards_partition():
    with tempfile.TemporaryDirectory() as tmp:
        setup(tmp)
        got = []
        for s in range(3):
            o = os.path.join(tmp, f"s{s}.jsonl")
            RR.run(args(tmp, o, shard=s, n_shards=3), H.window_row)
            got += [json.loads(l)["file"] for l in open(o)]
        ref = os.path.join(tmp, "ref.jsonl"); H.rows(args(tmp, ref))
        assert sorted(got) == sorted(json.loads(l)["file"] for l in open(ref))
