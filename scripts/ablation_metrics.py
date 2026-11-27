#!/usr/bin/env python3
"""Metrics for SDV-LOAM multi-camera ablation runs (KITTI odometry ground truth).

Expected layout:  <root>/<variant>/run_<k>/{traj.tum, selection_log.csv, run_status.txt}

Per run:
  * Trajectory: traj.tum holds T_WL (Velodyne pose). Converted to cam0 with
    T_WC0 = T_WL * T_LC0^-1, where T_LC0 (p_cam0 = R p_velo + t) is read from the
    SDV-LOAM sensor file (rows 2-4). The identity placeholder written before
    initialization (first line) is discarded.
  * Association to GT by timestamp against times.txt (tolerance 5 ms).
  * ATE: evo APE, translation part, SE(3) Umeyama alignment without scale, RMSE (m).
  * RTE (%) / RRE (deg/100 m): KITTI devkit protocol (lengths 100..800 m, step 10 frames).
  * RPE delta=1 frame on degraded vs clean frame pairs (pair is degraded if either frame
    has degraded=1 in any camera manifest).
  * Selection log: switches, % frames on a degraded active camera, detection delay,
    mean selection/pipeline time.
  * A run is invalid if valid poses < 95% of the GT length.

Outputs in <root>: resultados_por_execucao.csv, resumo.csv, tabela_ablacao.tex, figs/*.png
"""
import argparse
import csv
import math
import os
import re
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evo.core import metrics
from evo.core.trajectory import PoseTrajectory3D

VARIANT_ORDER = [
    "full", "no_image_quality_metrics", "no_temporal_confidence", "no_tracking_policy",
    "no_hysteresis", "no_eligibility_filter", "window_05", "window_10", "window_20",
    "fixed_cam0", "fixed_cam1",
]
KITTI_LENGTHS = [100, 200, 300, 400, 500, 600, 700, 800]
KITTI_STEP = 10
TIME_TOL = 0.005
VALID_RATIO = 0.95


# ---------------------------------------------------------------- loading
def load_kitti_poses(path):
    poses = []
    with open(path) as f:
        for line in f:
            vals = line.split()
            if not vals:
                continue
            if len(vals) != 12:
                raise ValueError("%s: expected 12 values per line, got %d" % (path, len(vals)))
            T = np.eye(4)
            T[:3, :] = np.array(vals, dtype=float).reshape(3, 4)
            poses.append(T)
    return np.array(poses)


def load_sensor_T_LC(path):
    with open(path) as f:
        rows = [l.split() for l in f if l.strip()]
    T = np.eye(4)
    T[:3, :] = np.array(rows[1:4], dtype=float)
    return T


def quat_xyzw_to_R(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def load_tum(path):
    stamps, poses = [], []
    with open(path) as f:
        for line in f:
            v = line.split()
            if len(v) != 8:
                continue
            T = np.eye(4)
            T[:3, :3] = quat_xyzw_to_R([float(x) for x in v[4:8]])
            T[:3, 3] = [float(x) for x in v[1:4]]
            stamps.append(float(v[0]))
            poses.append(T)
    return np.array(stamps), np.array(poses)


def load_manifest_flags(path, n_frames):
    flags = np.zeros(n_frames, dtype=bool)
    with open(path) as f:
        for row in csv.DictReader(f):
            idx = int(row["index"])
            if idx < n_frames and int(row["degraded"]) == 1:
                flags[idx] = True
    return flags


def intervals_from_flags(flags):
    out, start = [], None
    for i, v in enumerate(flags):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


def match_frames(stamps, times):
    idx = np.searchsorted(times, stamps)
    idx = np.clip(idx, 1, len(times) - 1)
    left = times[idx - 1]
    right = times[idx]
    idx = np.where(np.abs(stamps - left) <= np.abs(stamps - right), idx - 1, idx)
    ok = np.abs(times[idx] - stamps) <= TIME_TOL
    return idx, ok


# ---------------------------------------------------------------- metrics
def rot_angle(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0)))


def compute_ate(gt, est, stamps):
    ref = PoseTrajectory3D(poses_se3=list(gt), timestamps=stamps)
    trj = PoseTrajectory3D(poses_se3=list(est), timestamps=stamps)
    trj.align(ref, correct_scale=False)
    ape = metrics.APE(metrics.PoseRelation.translation_part)
    ape.process_data((ref, trj))
    return ape.get_statistic(metrics.StatisticsType.rmse), np.array(trj.positions_xyz)


def kitti_devkit_errors(gt, est):
    """KITTI odometry devkit (evaluate_odometry.cpp) translational/rotational errors."""
    dist = np.zeros(len(gt))
    for i in range(1, len(gt)):
        dist[i] = dist[i - 1] + np.linalg.norm(gt[i, :3, 3] - gt[i - 1, :3, 3])
    t_errs, r_errs = [], []
    for first in range(0, len(gt), KITTI_STEP):
        for length in KITTI_LENGTHS:
            later = np.nonzero(dist > dist[first] + length)[0]
            if len(later) == 0:
                continue
            last = later[0]
            d_gt = np.linalg.inv(gt[first]) @ gt[last]
            d_est = np.linalg.inv(est[first]) @ est[last]
            err = np.linalg.inv(d_est) @ d_gt
            t_errs.append(np.linalg.norm(err[:3, 3]) / length)
            r_errs.append(rot_angle(err[:3, :3]) / length)
    if not t_errs:
        return float("nan"), float("nan")
    return float(np.mean(t_errs)) * 100.0, float(np.mean(r_errs)) * 180.0 / math.pi * 100.0


def rpe_split(gt, est, frame_idx, degraded_any):
    """RPE with delta = 1 frame, split into degraded and clean pairs."""
    tr = {True: [], False: []}
    rr = {True: [], False: []}
    for k in range(len(frame_idx) - 1):
        i, j = frame_idx[k], frame_idx[k + 1]
        if j != i + 1:
            continue
        err = np.linalg.inv(np.linalg.inv(est[k]) @ est[k + 1]) @ (np.linalg.inv(gt[k]) @ gt[k + 1])
        key = bool(degraded_any[i] or degraded_any[j])
        tr[key].append(np.linalg.norm(err[:3, 3]))
        rr[key].append(math.degrees(rot_angle(err[:3, :3])))

    def rmse(v):
        return float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")

    return {
        "rpe_t_deg_m": rmse(tr[True]), "rpe_r_deg_deg": rmse(rr[True]), "n_pairs_deg": len(tr[True]),
        "rpe_t_clean_m": rmse(tr[False]), "rpe_r_clean_deg": rmse(rr[False]), "n_pairs_clean": len(tr[False]),
    }


def selection_metrics(sel_path, times, cam_flags):
    out = {"switches": float("nan"), "pct_active_degraded": float("nan"), "detection_delay_frames": float("nan"),
           "n_delay_events": 0, "n_delay_censored": 0, "t_selection_ms": float("nan"), "t_pipeline_ms": float("nan"),
           "selection_frames": 0}
    if not os.path.isfile(sel_path):
        return out, None
    with open(sel_path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return out, None
    stamps = np.array([float(r["timestamp"]) for r in rows])
    active = np.array([int(r["active_cam"]) for r in rows])
    idx, ok = match_frames(stamps, times)
    out["selection_frames"] = len(rows)
    out["switches"] = int(sum(int(r["switch"]) for r in rows))
    out["t_selection_ms"] = float(np.mean([float(r["t_selection_ms"]) for r in rows]))
    out["t_pipeline_ms"] = float(np.mean([float(r["t_pipeline_ms"]) for r in rows]))

    active_by_frame = np.full(len(times), -1)
    active_by_frame[idx[ok]] = active[ok]

    if cam_flags:
        on_degraded = [cam_flags[c][f] for f, c in zip(idx[ok], active[ok]) if c in cam_flags]
        out["pct_active_degraded"] = 100.0 * float(np.mean(on_degraded)) if on_degraded else float("nan")
        delays, censored = [], 0
        for cam, flags in cam_flags.items():
            for s, e in intervals_from_flags(flags):
                if active_by_frame[s] != cam:
                    continue
                away = [f for f in range(s, e + 1) if active_by_frame[f] not in (cam, -1)]
                if away:
                    delays.append(away[0] - s)
                else:
                    delays.append(e - s + 1)
                    censored += 1
        out["detection_delay_frames"] = float(np.mean(delays)) if delays else float("nan")
        out["n_delay_events"] = len(delays)
        out["n_delay_censored"] = censored
    return out, active_by_frame


DROP_RE = re.compile(r"camera (\d+) received:.*drops: img_old=(\d+) lidar_old=(\d+)")


def count_dropped_messages(stdout_path):
    """Sum of the last per-camera drop counters printed by the node (nan if never printed)."""
    if not os.path.isfile(stdout_path):
        return float("nan")
    last = {}
    with open(stdout_path, errors="replace") as f:
        for line in f:
            m = DROP_RE.search(line)
            if m:
                last[int(m.group(1))] = int(m.group(2)) + int(m.group(3))
    return sum(last.values()) if last else float("nan")


# ---------------------------------------------------------------- per run
def evaluate_run(run_dir, gt, times, T_LC0, cam_flags):
    res = {"run_dir": run_dir}
    stamps, T_WL = load_tum(os.path.join(run_dir, "traj.tum"))
    res["poses_raw"] = len(stamps)
    keep = np.array([not (np.allclose(T[:3, :3], np.eye(3)) and np.allclose(T[:3, 3], 0.0)) for T in T_WL], dtype=bool)
    stamps, T_WL = stamps[keep], T_WL[keep]
    idx, ok = match_frames(stamps, times) if len(stamps) else (np.array([], int), np.array([], bool))
    stamps, T_WL, idx = stamps[ok], T_WL[ok], idx[ok]
    _, first = np.unique(idx, return_index=True)
    stamps, T_WL, idx = stamps[first], T_WL[first], idx[first]
    res["poses_valid"] = len(idx)
    res["valid"] = int(len(idx) >= VALID_RATIO * len(gt))

    res["dropped_msgs"] = count_dropped_messages(os.path.join(run_dir, "stdout.log"))
    sel, active_by_frame = selection_metrics(os.path.join(run_dir, "selection_log.csv"), times, cam_flags)
    res.update(sel)
    res["_active_by_frame"] = active_by_frame

    if len(idx) < 10:
        res.update({"ate_m": float("nan"), "rte_pct": float("nan"), "rre_deg_100m": float("nan")})
        return res

    T_LC0_inv = np.linalg.inv(T_LC0)
    est = np.array([T @ T_LC0_inv for T in T_WL])
    gt_m = gt[idx]
    res["ate_m"], res["_aligned_xyz"] = compute_ate(gt_m, est, stamps)
    res["_frame_idx"] = idx
    res["rte_pct"], res["rre_deg_100m"] = kitti_devkit_errors(gt_m, est)
    degraded_any = np.zeros(len(gt), dtype=bool)
    for flags in cam_flags.values():
        degraded_any |= flags
    res.update(rpe_split(gt_m, est, idx, degraded_any))
    return res


# ---------------------------------------------------------------- reporting
SUMMARY_COLS = ["ate_m", "rte_pct", "rre_deg_100m", "rpe_t_deg_m", "rpe_t_clean_m", "switches",
                "pct_active_degraded", "detection_delay_frames", "t_selection_ms", "t_pipeline_ms"]
RUN_COLS = ["variant", "run", "valid", "poses_raw", "poses_valid", "selection_frames", "dropped_msgs"] + SUMMARY_COLS + [
    "rpe_r_deg_deg", "n_pairs_deg", "rpe_r_clean_deg", "n_pairs_clean", "n_delay_events", "n_delay_censored"]


def fmt(v, nd=3):
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    if isinstance(v, float):
        return ("%." + str(nd) + "f") % v
    return str(v)


def mean_std(vals):
    vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), float("nan")
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def write_outputs(root, results, gt):
    with open(os.path.join(root, "resultados_por_execucao.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(RUN_COLS)
        for r in results:
            w.writerow([fmt(r.get(c, float("nan")), 6) for c in RUN_COLS])

    variants = sorted({r["variant"] for r in results},
                      key=lambda v: (VARIANT_ORDER.index(v) if v in VARIANT_ORDER else 99, v))
    summary = []
    for v in variants:
        runs = [r for r in results if r["variant"] == v]
        valid = [r for r in runs if r["valid"]]
        row = {"variant": v, "n_runs": len(runs), "n_valid": len(valid)}
        for c in SUMMARY_COLS:
            row[c + "_mean"], row[c + "_std"] = mean_std([r[c] for r in valid])
        ate_m, ate_s = row["ate_m_mean"], row["ate_m_std"]
        row["ate_cv_pct"] = 100.0 * ate_s / ate_m if ate_m and not math.isnan(ate_s) else float("nan")
        summary.append(row)

    cols = ["variant", "n_runs", "n_valid", "ate_cv_pct"] + [c + s for c in SUMMARY_COLS for s in ("_mean", "_std")]
    with open(os.path.join(root, "resumo.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for row in summary:
            w.writerow([fmt(row[c], 6) for c in cols])

    tex_cols = [("ate_m", "ATE (m)", 2), ("rte_pct", "RTE (\\%)", 2), ("rre_deg_100m", "RRE ($^\\circ$/100\\,m)", 3),
                ("switches", "Trocas", 1), ("pct_active_degraded", "C\\^am. degr. (\\%)", 1),
                ("t_selection_ms", "$t_{sel}$ (ms)", 2), ("t_pipeline_ms", "$t_{pip}$ (ms)", 1)]
    with open(os.path.join(root, "tabela_ablacao.tex"), "w") as f:
        f.write("\\begin{tabular}{l" + "c" * len(tex_cols) + "}\n\\toprule\n")
        f.write("Variante & " + " & ".join(h for _, h, _ in tex_cols) + " \\\\\n\\midrule\n")
        for row in summary:
            cells = []
            for c, _, nd in tex_cols:
                m, s = row[c + "_mean"], row[c + "_std"]
                cells.append("--" if math.isnan(m) else ("$%s \\pm %s$" % (fmt(m, nd), fmt(s, nd)) if not math.isnan(s) else "$%s$" % fmt(m, nd)))
            f.write(row["variant"].replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    return summary


def median_run(results, variant):
    runs = [r for r in results if r["variant"] == variant and r["valid"] and "_aligned_xyz" in r]
    if not runs:
        return None
    runs.sort(key=lambda r: r["ate_m"])
    return runs[len(runs) // 2]


def make_figures(root, results, summary, gt, cam_flags):
    figdir = os.path.join(root, "figs")
    os.makedirs(figdir, exist_ok=True)

    candidates = [s for s in summary if s["variant"] not in ("full", "fixed_cam0", "fixed_cam1")
                  and not math.isnan(s["ate_m_mean"])]
    best = min(candidates, key=lambda s: s["ate_m_mean"])["variant"] if candidates else None
    show = [v for v in ["full", best, "fixed_cam0", "fixed_cam1"] if v]

    plt.figure(figsize=(7, 7))
    plt.plot(gt[:, 0, 3], gt[:, 2, 3], "k-", lw=1.5, label="GT")
    for v in dict.fromkeys(show):
        r = median_run(results, v)
        if r is not None:
            xyz = r["_aligned_xyz"]
            plt.plot(xyz[:, 0], xyz[:, 2], lw=1, label="%s (ATE %.2f m)" % (v, r["ate_m"]))
    plt.axis("equal"); plt.xlabel("x (m)"); plt.ylabel("z (m)"); plt.legend(fontsize=8); plt.grid(alpha=0.3)
    plt.title("Trajetorias (execucao mediana por variante)")
    plt.tight_layout(); plt.savefig(os.path.join(figdir, "trajetorias.png"), dpi=150); plt.close()

    variants = [s["variant"] for s in summary]
    fig, axes = plt.subplots(len(variants), 1, figsize=(10, 1.2 * len(variants) + 1), sharex=True, squeeze=False)
    colors = {0: "tab:blue", 1: "tab:orange"}
    for ax, v in zip(axes[:, 0], variants):
        for cam, flags in cam_flags.items():
            for s, e in intervals_from_flags(flags):
                ax.axvspan(s, e, color=colors.get(cam, "gray"), alpha=0.2, lw=0)
        r = median_run(results, v)
        if r is not None and r["_active_by_frame"] is not None:
            a = r["_active_by_frame"].astype(float)
            a[a < 0] = np.nan
            ax.step(np.arange(len(a)), a, where="post", color="k", lw=1)
        ax.set_yticks(sorted(cam_flags) or [0, 1]); ax.set_ylim(-0.5, 1.5)
        ax.set_ylabel(v, rotation=0, ha="right", fontsize=8)
    axes[-1, 0].set_xlabel("quadro (sombreado: cam0 azul, cam1 laranja degradadas)")
    plt.tight_layout(); plt.savefig(os.path.join(figdir, "camera_ativa.png"), dpi=150); plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--times", required=True)
    ap.add_argument("--sensor-cam0", required=True, help="SDV-LOAM sensor file of cam0 (T_LC0)")
    ap.add_argument("--manifest", action="append", default=[], metavar="CAM_ID:PATH",
                    help="degradation manifest, e.g. 0:/path/manifest_degradation_image_0.csv")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    gt = load_kitti_poses(args.gt)
    times = np.loadtxt(args.times)
    if len(gt) != len(times):
        sys.exit("GT has %d poses but times has %d entries" % (len(gt), len(times)))
    T_LC0 = load_sensor_T_LC(args.sensor_cam0)
    cam_flags = {}
    for m in args.manifest:
        cam, path = m.split(":", 1)
        cam_flags[int(cam)] = load_manifest_flags(path, len(gt))

    results = []
    for variant in sorted(os.listdir(args.root)):
        vdir = os.path.join(args.root, variant)
        if not os.path.isdir(vdir):
            continue
        for run in sorted(os.listdir(vdir), key=lambda s: int(re.sub(r"\D", "", s) or 0)):
            rdir = os.path.join(vdir, run)
            if not run.startswith("run_") or not os.path.isdir(rdir):
                continue
            if not os.path.isfile(os.path.join(rdir, "traj.tum")):
                results.append({"variant": variant, "run": run, "valid": 0, "poses_raw": 0, "poses_valid": 0})
                print("%s/%s: FALHA (sem traj.tum)" % (variant, run))
                continue
            r = evaluate_run(rdir, gt, times, T_LC0, cam_flags)
            r["variant"], r["run"] = variant, run
            results.append(r)
            print("%s/%s: poses=%d/%d valid=%d ATE=%s RTE=%s RRE=%s switches=%s" % (
                variant, run, r["poses_valid"], len(gt), r["valid"], fmt(r["ate_m"]), fmt(r["rte_pct"]),
                fmt(r["rre_deg_100m"]), r["switches"]))

    for r in results:
        for c in RUN_COLS:
            r.setdefault(c, float("nan"))
        r.setdefault("_active_by_frame", None)
    summary = write_outputs(args.root, results, gt)
    for s in summary:
        print("%-26s n=%d/%d ATE %s +- %s m (CV %s%%)  RTE %s +- %s %%" % (
            s["variant"], s["n_valid"], s["n_runs"], fmt(s["ate_m_mean"]), fmt(s["ate_m_std"]),
            fmt(s["ate_cv_pct"], 1), fmt(s["rte_pct_mean"]), fmt(s["rte_pct_std"])))
    if not args.no_figures:
        make_figures(args.root, results, summary, gt, cam_flags)


if __name__ == "__main__":
    main()
