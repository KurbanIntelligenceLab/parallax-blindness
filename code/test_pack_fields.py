"""Unit tests for pack_fields.py (synthetic, CPU). Run: python test_pack_fields.py
Optional real-data check: python test_pack_fields.py --real <root> <family> [<family> ...] (packs the first 5 npz
of each family into a temporary archive and checks them; nothing is written outside the temp folder).

1. pack + unpack of a synthetic family (npz with depth_z / conf and float16/32/64, int8/64, unicode scalars and
   arrays, a compressed and an uncompressed npz, a truncated npz, a json report, a file symlink and a directory
   symlink): the truncated npz is listed as bad_npz in the index and not archived;
   every non-dense array is bit-identical after unpacking (np.load from the extracted files: dtype, shape, bytes),
   depth_z and conf are absent, the json is byte-identical, symlinks stay symlinks with the same target,
   archive paths are relative to the root.
2. verify() passes on the archive and fails when an archive entry is missing (archive of a different tree).
3. pack never overwrites an existing archive.
4. threaded reading (4 threads, chunks of 2 entries) gives a byte-identical archive to single-threaded reading.
"""
import os, sys, io, json, tarfile, tempfile, traceback, random
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack_fields as P                                                           # noqa: E402


def fake_fields(rng, i):
    return dict(depth_z=rng.normal(size=(4, 20, 24)).astype(np.float32),
                conf=rng.random(size=(4, 20, 24)).astype(np.float32),
                cam_trans=rng.normal(size=(4, 3)).astype(np.float32),
                cam_quats=rng.normal(size=(4, 4)).astype(np.float32),
                focal_px=rng.normal(size=4) * 500,
                res=np.int64(518), rba_gate=np.int8(i % 2), rba_lam_se=np.float16([0.1, 0.2]),
                rba_rule=np.str_('select'), seq_dir=np.str_(f'/N/scratch/x/seq_{i:03d}'),
                rba_twins=np.array(['a', 'bb', 'ccc']), cls_stats=rng.normal(size=(3, 6)).astype(np.float32),
                rba_decision=np.float32(np.nan) if i == 0 else np.float32(i))


def make_tree(root, n=6):
    rng = np.random.default_rng(1)
    fam = os.path.join(root, 'outputs', 'harness', 'famA')
    os.makedirs(os.path.join(fam, 'sub'))
    for i in range(n):
        d = fam if i % 2 == 0 else os.path.join(fam, 'sub')
        save = np.savez_compressed if i % 3 else np.savez
        save(os.path.join(d, f'__N__scratch__x__item_{i:03d}.npz'), **fake_fields(rng, i))
    with open(os.path.join(fam, 'report.json'), 'w') as f:
        json.dump({'auroc': 0.91, 'n': n}, f)
    with open(os.path.join(fam, 'sub', 'truncated_item.npz'), 'wb') as f:   # unreadable source npz
        f.write(b'PK\x03\x04 truncated')
    os.symlink('/N/project/elsewhere/item_x.npz', os.path.join(fam, 'linked_item.npz'))
    os.symlink('/N/project/elsewhere/dir', os.path.join(fam, 'linked_dir'))
    return 'outputs/harness/famA'


def test_roundtrip_bit_identical():
    with tempfile.TemporaryDirectory() as tmp:
        root, out, ext = os.path.join(tmp, 'S'), os.path.join(tmp, 'out'), os.path.join(tmp, 'ext')
        fam = make_tree(root)
        counts, size = P.pack(root, fam, out)
        assert counts['npz'] == 6 and counts['file'] == 1 and counts['link'] == 2 and counts['bad_npz'] == 1, counts
        arch = os.path.join(out, 'outputs__harness__famA.fields.tar')
        with tarfile.open(arch) as tar:
            names = tar.getnames()
            assert all(n.startswith('outputs/harness/famA') for n in names), names
            tar.extractall(ext, filter='tar') if hasattr(tarfile, 'data_filter') else tar.extractall(ext)
        n_checked = 0
        for d, _, files in os.walk(os.path.join(root, fam)):
            for f in files:
                src = os.path.join(d, f); rel = os.path.relpath(src, root); dst = os.path.join(ext, rel)
                if os.path.islink(src):
                    assert os.path.islink(dst) and os.readlink(dst) == os.readlink(src), rel
                elif f == 'truncated_item.npz':
                    assert not os.path.exists(dst), rel
                elif f.endswith('.npz'):
                    zs, zd = np.load(src), np.load(dst)
                    assert 'depth_z' not in zd.files and 'conf' not in zd.files, zd.files
                    assert sorted(zd.files) == sorted(k for k in zs.files if k not in ('depth_z', 'conf'))
                    for k in zd.files:
                        a, b = zs[k], zd[k]
                        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (rel, k)
                    n_checked += 1
                else:
                    assert open(src, 'rb').read() == open(dst, 'rb').read(), rel
        assert n_checked == 6
        assert os.path.islink(os.path.join(ext, fam, 'linked_dir'))
        idx = open(os.path.join(out, 'outputs__harness__famA.fields.index.tsv')).read().splitlines()
        assert len(idx) == 1 + 6 + 1 + 2 + 1 and all(('depth_z,conf' in l) for l in idx if l.startswith('npz')), idx[:3]
        assert any(l.startswith('bad_npz\toutputs/harness/famA/sub/truncated_item.npz') for l in idx), idx


def test_verify_pass_and_fail():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = os.path.join(tmp, 'S'), os.path.join(tmp, 'out')
        fam = make_tree(root)
        P.pack(root, fam, out)
        assert P.verify(root, fam, out, n=6)
        # a new source file that is not in the archive -> count mismatch -> FAIL
        np.savez(os.path.join(root, fam, 'late_item.npz'), cam_trans=np.zeros((4, 3), np.float32))
        assert not P.verify(root, fam, out, n=6)


def test_no_overwrite():
    with tempfile.TemporaryDirectory() as tmp:
        root, out = os.path.join(tmp, 'S'), os.path.join(tmp, 'out')
        fam = make_tree(root)
        P.pack(root, fam, out)
        arch = os.path.join(out, 'outputs__harness__famA.fields.tar')
        before = open(arch, 'rb').read()
        counts, _ = P.pack(root, fam, out)
        assert counts is None and open(arch, 'rb').read() == before


def test_threads_same_archive():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, 'S')
        fam = make_tree(root, n=9)
        P.pack(root, fam, os.path.join(tmp, 'o1'), threads=1)
        P.pack(root, fam, os.path.join(tmp, 'o4'), threads=4, chunk=2)
        a = open(os.path.join(tmp, 'o1', 'outputs__harness__famA.fields.tar'), 'rb').read()
        b = open(os.path.join(tmp, 'o4', 'outputs__harness__famA.fields.tar'), 'rb').read()
        assert a == b, 'threaded archive differs'


def real_check(root, families, k=5):
    """Pack the first k npz of each real family into a temp archive and check bit-identity (read-only on root)."""
    ok = True
    for fam in families:
        rels = []
        for kind, rel in P.walk_family(root, fam):
            if kind == 'npz':
                rels.append(rel)
            if len(rels) == k:
                break
        for rel in rels:
            data, kept, dropped = P.fields_npz(os.path.join(root, rel))
            good, why = P.check_one(os.path.join(root, rel), data)
            # the archive path: write into an in-memory tar and read it back
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode='w', format=tarfile.PAX_FORMAT) as t:
                P.add_bytes(t, rel, data, 0)
            buf.seek(0)
            with tarfile.open(fileobj=buf) as t:
                back = t.extractfile(rel).read()
            good2, why2 = P.check_one(os.path.join(root, rel), back)
            dense_gone = sorted(dropped) == ['conf', 'depth_z']
            print(f"REAL {'OK' if good and good2 and dense_gone else 'FAIL'}\t{rel}\tkept {len(kept)}\t"
                  f"dropped {','.join(dropped)}\tfields {len(data)} B\t{why}{why2}")
            ok &= good and good2 and dense_gone
        if not rels:
            print(f'REAL FAIL\t{fam}\tno npz found'); ok = False
    return ok


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--real':
        sys.exit(0 if real_check(sys.argv[2], sys.argv[3:]) else 1)
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); print('PASS', name)
            except Exception:
                fails += 1; print('FAIL', name); traceback.print_exc()
    print('all passed' if not fails else f'{fails} failed')
    sys.exit(1 if fails else 0)
