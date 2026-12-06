"""Split the scratch backup copy set into rsync units small enough to run many rsyncs in parallel.

On 2 Nov 2026 creating a file on /N/project took ~1-4 s and opening a file on /N/scratch ~0.2 s, so a backup unit
with tens of thousands of files cannot finish in one sequential rsync. This planner walks the live tree under
--root (no symlinks followed), prunes the folders that the rsync filter skips entirely, counts the entries of every
folder, and splits each requested unit top-down: a folder with <= --max_files entries is one unit; a larger folder is
replaced by its children, packed in order into groups of <= --max_files entries and <= --max_group paths (a child
folder that alone exceeds --max_files is split the same way).
Output: one unit per line, paths relative to --root separated by TABs (names may contain spaces).
The rsync filter still decides file by file what is copied; pruning here only avoids empty rsync calls.

  python backup_units.py --root $S --filter backup_filter.txt --max_files 2000 a6 e2 n1 outputs/rigor > units.txt
"""
import argparse
import os
import sys


def parse_filter(path):
    """Folders skipped as a whole by the filter: '- /X/' -> X; '- /X/*' -> every child of X except '+ /X/c/'."""
    skip, skip_children, keep = set(), set(), set()
    for line in open(path):
        line = line.strip()
        if line.startswith('- /') and line.endswith('/') and '*' not in line:
            skip.add(line[3:-1])
        elif line.startswith('- /') and line.endswith('/*') and line.count('*') == 1:
            skip_children.add(line[3:-2])
        elif line.startswith('+ /') and line.endswith('/') and '*' not in line:
            keep.add(line[3:-1])
    return skip, skip_children, keep


def pruned(rel, rules):
    skip, skip_children, keep = rules
    if rel in skip:
        return True
    parent = rel.rsplit('/', 1)[0] if '/' in rel else ''
    return parent in skip_children and rel not in keep


def count_tree(root, rel, rules, counts):
    """Entries (files + links + folders) under rel, pruned; fills counts[folder] for every folder."""
    n = 0
    try:
        it = sorted(os.scandir(os.path.join(root, rel)), key=lambda e: e.name)
    except (NotADirectoryError, FileNotFoundError):
        return 0
    for e in it:
        crel = f'{rel}/{e.name}'
        if pruned(crel, rules):
            continue
        n += 1
        if e.is_dir(follow_symlinks=False):
            n += count_tree(root, crel, rules, counts)
    counts[rel] = n
    return n


def split(root, rel, rules, counts, max_files, max_group):
    """Folders with > max_files entries are split; their children (small folders and loose files) are packed in
    order into groups of <= max_files entries and <= max_group paths; large child folders are split again."""
    if counts.get(rel, 0) <= max_files:
        yield [rel]
        return
    group, size = [], 0
    for e in sorted(os.scandir(os.path.join(root, rel)), key=lambda e: e.name):
        crel = f'{rel}/{e.name}'
        if pruned(crel, rules):
            continue
        n = 1 + (counts.get(crel, 0) if e.is_dir(follow_symlinks=False) else 0)
        if n > max_files:
            yield from split(root, crel, rules, counts, max_files, max_group)
            continue
        if group and (size + n > max_files or len(group) >= max_group):
            yield group
            group, size = [], 0
        group.append(crel)
        size += n
    if group:
        yield group


def plan(root, units, rules, max_files=2000, max_group=500):
    for u in units:
        p = os.path.join(root, u)
        if not os.path.lexists(p):
            print(f'MISSING unit {u}', file=sys.stderr)
            continue
        if pruned(u, rules):
            continue
        if os.path.islink(p) or not os.path.isdir(p):
            yield [u]
            continue
        counts = {}
        count_tree(root, u, rules, counts)
        yield from split(root, u, rules, counts, max_files, max_group)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    ap.add_argument('--filter', required=True)
    ap.add_argument('--max_files', type=int, default=2000)
    ap.add_argument('--max_group', type=int, default=500)
    ap.add_argument('units', nargs='+')
    a = ap.parse_args()
    rules = parse_filter(a.filter)
    n = 0
    for unit in plan(a.root, a.units, rules, a.max_files, a.max_group):
        assert not any('\t' in p or '\n' in p for p in unit), unit
        print('\t'.join(unit))
        n += 1
    print(f'{n} units', file=sys.stderr)


if __name__ == '__main__':
    main()
