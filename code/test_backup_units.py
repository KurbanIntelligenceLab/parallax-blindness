"""Unit tests for backup_units.py (synthetic tree, CPU). Run: python test_backup_units.py

1. Every file of the tree (outside the pruned folders) is covered by exactly one unit, directly or through a folder
   unit; no unit path points at or into a pruned folder (the filter drops pruned folders inside folder units);
   kept children of a '- /X/*' folder are still covered.
2. No unit holds more than max_files entries or max_group paths; small sibling folders are grouped (few units); a small tree is
   one unit; names with spaces survive; symlinks to folders are listed as entries and are not followed.
"""
import os, sys, tempfile, traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backup_units as B                                                          # noqa: E402


def touch(p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w').close()


def make(root):
    for i in range(30):
        touch(f'{root}/big/flat/f{i:03d}.npz')
    for j in range(4):
        for i in range(6):
            touch(f'{root}/big/deep/d{j}/x{i}.json')
    for i in range(3):
        touch(f'{root}/big/loose{i}.txt')
    touch(f'{root}/big/with space (dev).tmpl')
    for i in range(5):
        touch(f'{root}/big/raw/frame{i}.png')            # skipped as a whole
        touch(f'{root}/big/traj/spp-{i}/f.jpg')          # children skipped ...
    touch(f'{root}/big/traj/_adapter/a.json')            # ... except this one
    touch(f'{root}/small/a.txt')
    os.makedirs(f'{root}/elsewhere/sub')
    touch(f'{root}/elsewhere/sub/z.txt')
    os.symlink(f'{root}/elsewhere', f'{root}/big/link_dir')
    flt = os.path.join(os.path.dirname(root), 'filter.txt')
    with open(flt, 'w') as f:
        f.write('# test\n+ /big/traj/_adapter/\n+ /big/traj/_adapter/**\n- /big/raw/\n- /big/traj/*\n')
    return flt


def covered(rel, units):
    return sum(1 for u in units for p in u if rel == p or rel.startswith(p + '/'))


def test_cover_and_limits():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, 'S'); flt = make(root)
        rules = B.parse_filter(flt)
        units = list(B.plan(root, ['big', 'small'], rules, max_files=8, max_group=4))
        files = []
        for d, dirs, fs in os.walk(root):
            for x in fs + [y for y in dirs if os.path.islink(os.path.join(d, y))]:
                files.append(os.path.relpath(os.path.join(d, x), root))
        for rel in files:
            if rel.startswith('elsewhere'):
                continue
            n = covered(rel, units)
            if rel.startswith('big/raw/') or (rel.startswith('big/traj/spp-')):
                # a pruned folder may sit inside a folder unit (the rsync filter drops it), but no unit path
                # may point at or into it
                pf = '/'.join(rel.split('/')[:3])
                assert not any(q == pf or q.startswith(pf + '/') for u in units for q in u), (rel, units)
            else:
                assert n == 1, (rel, n, units)
        assert ['small'] in units, units
        assert ['big/link_dir'] not in units and any('big/link_dir' in u for u in units)
        assert any('big/with space (dev).tmpl' in u for u in units)
        assert any('big/traj' in u or 'big/traj/_adapter' in u for u in units), units
        for u in units:
            tot = 0
            for q in u:
                c = {}
                tot += 1 + (B.count_tree(root, q, rules, c) if os.path.isdir(os.path.join(root, q)) and not os.path.islink(os.path.join(root, q)) else 0)
            # a single folder unit may exceed max_files only if it has no subfolders to split on (flat folder: split
            # into file groups instead, so never) -> every unit holds <= max_files entries (+1 for its own folder)
            assert tot <= 8 + 1 and len(u) <= 4, (u, tot)
        assert len(units) < 16, len(units)

if __name__ == '__main__':
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn(); print('PASS', name)
            except Exception:
                fails += 1; print('FAIL', name); traceback.print_exc()
    print('all passed' if not fails else f'{fails} failed')
    sys.exit(1 if fails else 0)
