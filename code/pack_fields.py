"""Pack the decision fields of model-output npz files into one tar archive per output family (scratch backup).

Every harness / rigor / val ... output file is an npz (a zip of .npy members). Almost all of its bytes are the two
dense arrays depth_z and conf (4 x H x W float32 each); the rest are the decision-free fields (cam_trans, cam_quats,
focal_px, rba_*, cls_stats, ra_*, seq_dir, ...), about 1-2 KB per file. This tool keeps the fields only:
for every source npz it writes a new npz that holds the source's .npy members byte for byte (the member bytes are
copied, never re-serialised, so every kept array is bit-identical), minus depth_z.npy and conf.npy.
Other regular files in the family (json / jsonl / log / txt reports, <= --max_other_mb) are stored verbatim;
symlinks are stored as symlinks (not followed). Paths inside the archive are relative to --root, so unpacking with
`tar -xf <archive> -C <dir>` gives <dir>/outputs/<family>/... with the same relative paths as on scratch.

Reads run in --threads worker threads per family (scratch reads are latency-bound); entries are written in the
sorted walk order, so the archive does not depend on the thread count. Partial files are named .part<pid> and
renamed when complete; an existing archive is never overwritten (a re-run skips finished families).

Next to each archive, <name>.index.tsv lists one row per entry: kind (npz / file / link / bad_npz / skipped_big),
path, source bytes, source mtime, kept members, dropped members (for bad_npz: the read error). A source npz that is
not a readable zip (e.g. truncated by a killed job) is listed as bad_npz and not archived.

  pack:    python pack_fields.py pack --root $S --family outputs/harness/rba_final --out $R/scratch_backup/outputs_fields
  verify:  python pack_fields.py verify --root $S --family outputs/harness/rba_final --out ... --n 50
           (entry counts vs the source tree, and for n random npz: every kept array equal in dtype, shape and bytes,
            dropped members exactly the dense ones)
"""
import argparse
import io
import os
import random
import sys
import tarfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

DENSE = ('depth_z.npy', 'conf.npy')


def archive_name(family):
    return family.strip('/').replace('/', '__') + '.fields.tar'


def walk_family(root, family):
    """Yield (kind, relpath) for every entry under root/family, symlinks not followed, sorted for determinism."""
    base = os.path.join(root, family)
    if os.path.islink(base):
        yield 'link', family
        return
    for d, dirs, files in os.walk(base):
        dirs.sort()
        for name in sorted(dirs):
            p = os.path.join(d, name)
            if os.path.islink(p):
                yield 'link', os.path.relpath(p, root)
        for name in sorted(files):
            p = os.path.join(d, name)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                yield 'link', rel
            elif name.endswith('.npz'):
                yield 'npz', rel
            else:
                yield 'file', rel


def fields_npz(src):
    """Bytes of a new npz holding src's members except the dense ones (member bytes copied as is)."""
    buf = io.BytesIO()
    kept, dropped = [], []
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            if info.filename in DENSE:
                dropped.append(info.filename[:-4])
                continue
            data = zin.read(info.filename)
            zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zout.writestr(zi, data)
            kept.append(info.filename[:-4])
    return buf.getvalue(), kept, dropped


def add_bytes(tar, rel, data, mtime):
    ti = tarfile.TarInfo(rel)
    ti.size = len(data)
    ti.mtime = int(mtime)
    ti.mode = 0o644
    tar.addfile(ti, io.BytesIO(data))


def read_entry(root, kind, rel, max_other_mb):
    """Everything needed to write one archive entry (runs in a worker thread: scratch reads are latency-bound)."""
    src = os.path.join(root, rel)
    st = os.lstat(src)
    if kind == 'link':
        return kind, rel, st, os.readlink(src), None, None
    if kind == 'npz':
        try:
            data, kept, dropped = fields_npz(src)
        except (zipfile.BadZipFile, EOFError, OSError, ValueError, zlib.error) as e:
            # unreadable source (e.g. truncated by a killed job): listed in the index, not archived
            return 'bad_npz', rel, st, f'{type(e).__name__}: {e}'.replace('\t', ' ')[:200], None, None
        return kind, rel, st, data, kept, dropped
    if st.st_size > max_other_mb * 1e6:
        return 'skipped_big', rel, st, None, None, None
    with open(src, 'rb') as f:
        return kind, rel, st, f.read(), None, None


def pack(root, family, out, max_other_mb=256, threads=8, chunk=2000):
    os.makedirs(out, exist_ok=True)
    name = archive_name(family)
    if os.path.exists(os.path.join(out, name)):
        print(f'EXISTS {family}: {name} kept as is (archives are never overwritten)', flush=True)
        return None, os.path.getsize(os.path.join(out, name))
    tag = f'.part{os.getpid()}'  # unique per process: a stopped run's partial file is never written over
    tmp_tar, tmp_idx = os.path.join(out, name + tag), os.path.join(out, name[:-4] + '.index.tsv' + tag)
    t0, counts, nbytes = time.time(), {'npz': 0, 'file': 0, 'link': 0, 'skipped_big': 0, 'bad_npz': 0}, 0
    entries = list(walk_family(root, family))
    with tarfile.open(tmp_tar, 'w', format=tarfile.PAX_FORMAT) as tar, open(tmp_idx, 'w') as idx, \
            ThreadPoolExecutor(max_workers=threads) as pool:
        idx.write('kind\tpath\tsrc_bytes\tsrc_mtime\tkept\tdropped\n')
        for i in range(0, len(entries), chunk):
            jobs = entries[i:i + chunk]
            # pool.map keeps the input order, so the archive and index order is the sorted walk order
            for kind, rel, st, payload, kept, dropped in pool.map(
                    lambda e: read_entry(root, e[0], e[1], max_other_mb), jobs):
                if kind == 'link':
                    ti = tarfile.TarInfo(rel)
                    ti.type, ti.linkname, ti.mtime = tarfile.SYMTYPE, payload, int(st.st_mtime)
                    tar.addfile(ti)
                    idx.write(f'link\t{rel}\t0\t{st.st_mtime:.0f}\t\t{payload}\n')
                elif kind == 'npz':
                    add_bytes(tar, rel, payload, st.st_mtime)
                    idx.write(f'npz\t{rel}\t{st.st_size}\t{st.st_mtime:.0f}\t{",".join(kept)}\t{",".join(dropped)}\n')
                    nbytes += st.st_size
                elif kind == 'file':
                    add_bytes(tar, rel, payload, st.st_mtime)
                    idx.write(f'file\t{rel}\t{st.st_size}\t{st.st_mtime:.0f}\t\t\n')
                elif kind == 'bad_npz':
                    idx.write(f'bad_npz\t{rel}\t{st.st_size}\t{st.st_mtime:.0f}\t\t{payload}\n')
                else:
                    idx.write(f'skipped_big\t{rel}\t{st.st_size}\t{st.st_mtime:.0f}\t\t\n')
                counts[kind] += 1
    os.replace(tmp_tar, os.path.join(out, name))
    os.replace(tmp_idx, os.path.join(out, name[:-4] + '.index.tsv'))
    size = os.path.getsize(os.path.join(out, name))
    print(f'PACKED {family}\tnpz {counts["npz"]}\tfile {counts["file"]}\tlink {counts["link"]}\tskipped_big '
          f'{counts["skipped_big"]}\tbad_npz {counts["bad_npz"]}\tsrc_npz_bytes {nbytes}\tarchive_bytes {size}\tseconds {time.time() - t0:.0f}',
          flush=True)
    return counts, size


def same_array(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_one(src, packed_bytes):
    """True if packed holds exactly src's non-dense members, with identical .npy bytes and identical arrays
    (dtype, shape, bytes), and none of the dense ones."""
    with zipfile.ZipFile(src) as zs, zipfile.ZipFile(io.BytesIO(packed_bytes)) as zp:
        want = sorted(n for n in zs.namelist() if n not in DENSE)
        if sorted(zp.namelist()) != want:
            return False, f'members {sorted(zp.namelist())} != {want}'
        for n in want:
            a, b = zs.read(n), zp.read(n)
            if a != b:
                return False, f'member {n}: .npy bytes differ'
            try:
                x = np.lib.format.read_array(io.BytesIO(a), allow_pickle=False)
                y = np.lib.format.read_array(io.BytesIO(b), allow_pickle=False)
            except ValueError:  # object arrays: the byte comparison above is the check
                continue
            if not same_array(x, y):
                return False, f'array {n} differs'
    return True, ''


def verify(root, family, out, n=50, seed=0):
    path = os.path.join(out, archive_name(family))
    bad = set()
    with open(path[:-4] + '.index.tsv') as f:
        for line in f:
            if line.startswith('bad_npz\t'):
                bad.add(line.split('\t')[1])
    src = {'npz': [], 'file': [], 'link': []}
    for kind, rel in walk_family(root, family):
        if not (kind == 'npz' and rel in bad):
            src[kind].append(rel)
    with tarfile.open(path) as tar:
        members = {m.name: m for m in tar.getmembers()}
        n_arch = {'npz': sum(1 for k in members if k.endswith('.npz') and members[k].isfile()),
                  'link': sum(1 for m in members.values() if m.issym())}
        n_arch['file'] = sum(1 for m in members.values() if m.isfile()) - n_arch['npz']
        miss = [r for k in src for r in src[k] if r not in members]
        nbad, bad = len(bad), []
        sample = random.Random(seed).sample(src['npz'], min(n, len(src['npz'])))
        for rel in sample:
            if rel not in members:
                continue  # already counted in `miss`
            ok, why = check_one(os.path.join(root, rel), tar.extractfile(members[rel]).read())
            if not ok:
                bad.append(f'{rel}: {why}')
        for rel in random.Random(seed).sample(src['file'], min(5, len(src['file']))):
            if rel not in members:
                continue
            with open(os.path.join(root, rel), 'rb') as f:
                if f.read() != tar.extractfile(members[rel]).read():
                    bad.append(f'{rel}: file bytes differ')
    counts_ok = all(n_arch[k] == len(src[k]) for k in src) and not miss
    status = 'OK' if counts_ok and not bad else 'FAIL'
    print(f'VERIFY {status}\t{family}\tsrc npz/file/link {len(src["npz"])}/{len(src["file"])}/{len(src["link"])}\t'
          f'archive {n_arch["npz"]}/{n_arch["file"]}/{n_arch["link"]}\tmissing {len(miss)}\t'
          f'checked_npz {len(sample)}\tbad {len(bad)}\tunreadable_src_npz {nbad}', flush=True)
    for b in bad[:10]:
        print('   ', b)
    return status == 'OK'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['pack', 'verify'])
    ap.add_argument('--root', required=True, help='scratch root; archive paths are relative to it')
    ap.add_argument('--family', required=True, nargs='+', help='family folders relative to --root')
    ap.add_argument('--out', required=True, help='archive folder')
    ap.add_argument('--n', type=int, default=50, help='verify: random npz checked per family')
    ap.add_argument('--max_other_mb', type=float, default=256)
    ap.add_argument('--threads', type=int, default=8, help='pack: parallel reads within a family')
    a = ap.parse_args()
    ok = True
    for fam in a.family:
        if a.mode == 'pack':
            pack(a.root, fam, a.out, a.max_other_mb, a.threads)
        else:
            ok &= verify(a.root, fam, a.out, a.n)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
