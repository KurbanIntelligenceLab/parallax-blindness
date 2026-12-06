"""Contact sheet of one real frame per OOD-v2 recording (scene twin, s = 0, frame 0), to group recordings by physical room
(environment-level bootstrap, rigor_tables.py). Usage: rigor_montage.py ROOT OUT.png [cols] [thumb]; ROOT = .../f1_ood_v2_rn/traj/scene/s0.0000"""
import os, sys
import cv2
import numpy as np

root, out = sys.argv[1], sys.argv[2]
cols = int(sys.argv[3]) if len(sys.argv) > 3 else 9
th = int(sys.argv[4]) if len(sys.argv) > 4 else 200
first = {}
for it in sorted(os.listdir(root)):
    rec = it.rsplit("_", 1)[0]
    first.setdefault(rec, it)
tiles = []
for rec, it in sorted(first.items()):
    im = cv2.imread(os.path.join(root, it, "00.png"))
    im = cv2.resize(im, (th, th))
    cv2.putText(im, rec.replace("eth-", "E:").replace("tum-", "T:")[:22], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(im)
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
cv2.imwrite(out, np.vstack(rows))
print(len(first), "recordings ->", out)
