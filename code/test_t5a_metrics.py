"""Unit tests for the T5a analysis helpers (numpy only, no GPU).

1. kp_pose_check.pose_errors: predicted cameras equal to the GT cameras -> 0 deg / 0 deg / scale 1;
   a scaled copy -> scale ratio 2; the world-to-camera matrices fed as cam2world -> translation error ~180 deg.
2. t5a_paired on one output root against itself: every paired difference is 0 with CI [0, 0], and P(print 3D)
   equals harness_report's p3d_print for the same list (run with --out_root/--model/--list on real outputs).
3. (follow-up 21 Oct, --f3_list) t5a_paired_f3 against itself: differences 0, and P(hollow reported convex)
   equals harness_report.f3_metrics for the same list.
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
from kp_pose_check import pose_errors


def R_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([x, y, z, w])


def rot(axis, deg):
    a = np.radians(deg); axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root"); ap.add_argument("--model"); ap.add_argument("--list"); ap.add_argument("--f3_list")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    c2w = [np.eye(4)]
    for k in range(1, 4):
        T = np.eye(4); T[:3, :3] = rot(rng.normal(size=3), rng.uniform(0.5, 3)); T[:3, 3] = rng.normal(size=3) * 0.1; c2w.append(T)
    c2w = np.stack(c2w)
    tr, qu = c2w[:, :3, 3], np.stack([R_to_quat(P[:3, :3]) for P in c2w])
    r, t, s = pose_errors(tr, qu, c2w)
    assert r < 1e-4 and t < 1e-3 and abs(s - 1) < 1e-9, (r, t, s)
    r2, t2, s2 = pose_errors(2 * tr, qu, c2w)
    assert abs(s2 - 2) < 1e-9 and t2 < 1e-3, (t2, s2)
    inv = np.linalg.inv(c2w)
    r3, t3, s3 = pose_errors(inv[:, :3, 3], np.stack([R_to_quat(P[:3, :3]) for P in inv]), c2w)
    print(json.dumps({"identical": [r, t, s], "scaled_x2": [r2, t2, s2], "inverted": [r3, t3, s3]}))
    assert t3 > 90, t3
    print("pose_errors: OK")
    if a.out_root:
        from harness_report import f1_table, f1_metrics
        with tempfile.TemporaryDirectory() as d:
            rp = os.path.join(d, "p.json")
            subprocess.run([sys.executable, "t5a_paired.py", "--a", f"x={a.out_root}:{a.model}", "--b", f"y={a.out_root}:{a.model}",
                            "--f1", f"t={a.list}", "--n_boot", "200", "--report", rp], check=True, stdout=subprocess.DEVNULL)
            rows = json.load(open(rp))["t"]
        assert all(r["diff_b_minus_a"] == 0 and r["diff_ci"] == [0.0, 0.0] for r in rows)
        hr = f1_metrics(f1_table(os.path.join(a.out_root, a.model), a.list), 50)
        for r in rows:
            if r["cls"] == "print":
                h = next(x for x in hr["per_s"] if x["s"] == r["s"])["p3d_print"]
                assert abs(h - r["p3d_x"]) < 1e-12, (r["s"], h, r["p3d_x"])
        print(f"t5a_paired self-comparison ({len(rows)} rows) and agreement with harness_report: OK")
    if a.out_root and a.f3_list:
        from harness_report import f3_metrics
        with tempfile.TemporaryDirectory() as d:
            rp = os.path.join(d, "p3.json")
            subprocess.run([sys.executable, "t5a_paired_f3.py", "--a", f"x={a.out_root}:{a.model}", "--b", f"y={a.out_root}:{a.model}",
                            "--f3", f"t={a.f3_list}", "--n_boot", "200", "--report", rp], check=True, stdout=subprocess.DEVNULL)
            rows = json.load(open(rp))["t"]
        assert rows and all(r["diff_b_minus_a"] == 0 and r["diff_ci"] == [0.0, 0.0] for r in rows)
        hr = f3_metrics(os.path.join(a.out_root, a.model), a.f3_list, 50)
        for r in rows:
            h = next(x for x in hr["per_s"] if x["s"] == r["s"])["p_convex_on_hollow"]
            assert abs(h - r["p_convex_x"]) < 1e-12, (r["s"], h, r["p_convex_x"])
        print(f"t5a_paired_f3 self-comparison ({len(rows)} rows) and agreement with harness_report: OK")
