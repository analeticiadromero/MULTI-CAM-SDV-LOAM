#!/usr/bin/env python3
"""Evaluate ONE run of the single-camera (cam00) degradation experiment and apply the sanity checks.

Metrics reuse ablation_metrics.py (same alignment: SE(3) Umeyama without scale, ATE RMSE; RTE/RRE KITTI devkit;
frame 0 / identity poses dropped):
  * multi_sdvloam : ablation_metrics.evaluate_run (traj.tum + selection_log.csv), cam00 degradation flags.
  * sdvloam_cam0/1 (original SDV-LOAM): traj.txt (KITTI, camera k, no timestamps). Pose i = frame i only when
    poses == frames; otherwise the run is INCOMPLETE (no ATE). Converted to cam0: T_WC0 = T_WCk T_LCk T_LC0^-1.
Writes RUN_DIR/metrics.json and prints one line.

Sanity checks (exit 3 = stop the battery):
  * multi_sdvloam: no crash/watchdog; >= 95% of frames processed and with valid pose; active camera is cam01
    at some frame inside every degradation block; no switch to cam01 outside the blocks (false positive).
  * sdvloam_cam1: no crash/watchdog; complete trajectory; ATE consistent with the other sdvloam_cam1 runs of
    the same sequence (its input is byte-identical in every bag of the sequence): with >= 3 reference runs,
    fail if |ATE - mean| > 3 std; with fewer, only a warning if the difference is > 30% of the mean.
  * sdvloam_cam0: divergence / loss / crash are expected -> recorded only.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ablation_metrics as am  # noqa: E402

HOME = os.path.expanduser("~")
F = os.path.join(HOME, "SDV-LOAM_multi_abril")
SENSOR_CAM0 = os.path.join(F, "sensor", "09.txt")
SENSOR_CAMK = {"sdvloam_cam0": lambda seq: os.path.join(HOME, "SDV-LOAM_original", "sensor", seq + ".txt"),
               "sdvloam_cam1": lambda seq: os.path.join(F, "sensor", "09_cam1.txt")}
PRIOR_CAM1 = "/mnt/e/ANA/KITTI/RESULTADOS_v2/baseline_limpo/%s/mono_cam1/run_1/metrics.txt"


def nan():
    return float("nan")


def load_blocks(schedule, n):
    if not schedule:
        return []
    s = yaml.safe_load(open(schedule))
    return [(b["id"], b["start"], min(b["end"], n - 1)) for b in s["blocks"] if b["start"] < n]


def crash_info(run_dir):
    p = os.path.join(run_dir, "stdout.log")
    txt = open(p, errors="replace").read() if os.path.isfile(p) else ""
    return {"crash": int("process has died" in txt or "Segmentation fault" in txt),
            "lost_msgs": txt.count("LOST"), "resets": txt.count("RESETTING")}


def eval_original(run_dir, method, seq, gt, times):
    out = {"poses": 0, "complete": 0, "ate_m": nan(), "rte_pct": nan(), "rre_deg_100m": nan()}
    path = os.path.join(run_dir, "traj.txt")
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        out["status"] = "FAIL: no trajectory"
        return out
    T_WCk = am.load_kitti_poses(path)
    n = len(T_WCk)
    out["poses"] = n
    if n != len(gt):
        out["status"] = "INCOMPLETE: %d poses for %d frames (no timestamps -> correspondence unknown)" % (n, len(gt))
        return out
    X = am.load_sensor_T_LC(SENSOR_CAMK[method](seq)) @ np.linalg.inv(am.load_sensor_T_LC(SENSOR_CAM0))
    est = np.array([T @ X for T in T_WCk])
    idx = np.arange(1, n)
    out["ate_m"], _ = am.compute_ate(gt[idx], est[idx], times[idx])
    out["rte_pct"], out["rre_deg_100m"] = am.kitti_devkit_errors(gt[idx], est[idx])
    out["complete"] = 1
    out["status"] = "OK"
    return out


def eval_multi(run_dir, gt, times, blocks):
    out = {"status": "OK"}
    if not os.path.isfile(os.path.join(run_dir, "traj.tum")):
        out.update({"status": "FAIL: no traj.tum", "poses": 0, "selection_frames": 0, "ate_m": nan(),
                    "rte_pct": nan(), "rre_deg_100m": nan(), "switches": nan()})
        return out, None
    flags = np.zeros(len(gt), dtype=bool)
    for _, s, e in blocks:
        flags[s:e + 1] = True
    r = am.evaluate_run(run_dir, gt, times, am.load_sensor_T_LC(SENSOR_CAM0), {0: flags})
    for k in ("ate_m", "rte_pct", "rre_deg_100m", "switches", "selection_frames", "poses_valid", "poses_raw",
              "pct_active_degraded", "rpe_t_deg_m", "rpe_t_clean_m"):
        v = r.get(k, nan())
        out[k] = float(v) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (int, np.integer)) else v)
    out["poses"] = out.get("poses_valid", 0)
    return out, r.get("_active_by_frame")


def switch_events(run_dir, times):
    p = os.path.join(run_dir, "selection_log.csv")
    if not os.path.isfile(p):
        return []
    rows = list(csv.DictReader(open(p)))
    stamps = np.array([float(r["timestamp"]) for r in rows])
    idx, ok = am.match_frames(stamps, times)
    return [(int(idx[i]), int(rows[i]["active_cam"])) for i in range(len(rows)) if int(rows[i]["switch"]) == 1 and ok[i]]


def cam1_reference(root, seq, this_dir):
    vals = []
    for m in glob.glob(os.path.join(root, seq + "_*", "sdvloam_cam1", "run_*", "metrics.json")):
        if os.path.dirname(m) == this_dir or "smoke" in m:
            continue
        d = json.load(open(m))
        if d.get("complete") and not math.isnan(d.get("ate_m", nan())):
            vals.append(d["ate_m"])
    prior = PRIOR_CAM1 % seq
    if os.path.isfile(prior):
        for line in open(prior):
            if line.startswith("ate_m"):
                vals.append(float(line.split()[1]))
    return vals


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--method", required=True, choices=["sdvloam_cam0", "sdvloam_cam1", "multi_sdvloam"])
    ap.add_argument("--seq", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--times", required=True)
    ap.add_argument("--schedule", default="")
    ap.add_argument("--root", required=True)
    ap.add_argument("--smoke", action="store_true", help="cropped bag: skip the cross-bag ATE reference check")
    a = ap.parse_args()

    gt = am.load_kitti_poses(a.gt)
    times = np.loadtxt(a.times)
    n = len(gt)
    blocks = load_blocks(a.schedule, n)
    res = {"method": a.method, "frames": n, "blocks": blocks}
    res.update(crash_info(a.run_dir))
    wd = os.path.join(a.run_dir, "watchdog.txt")
    res["watchdog"] = open(wd).readline().strip() if os.path.isfile(wd) else ""
    fails, warns = [], []

    if a.method == "multi_sdvloam":
        m, active = eval_multi(a.run_dir, gt, times, blocks)
        res.update(m)
        res["tracked_pct"] = 100.0 * res.get("poses", 0) / n
        res["processed_pct"] = 100.0 * res.get("selection_frames", 0) / n
        ev = switch_events(a.run_dir, times)
        res["switch_events"] = ev
        in_block = lambda f: any(s <= f <= e for _, s, e in blocks)
        res["false_positives"] = [f for f, c in ev if c == 1 and not in_block(f)]
        res["block_switch"] = {}
        for bid, s, e in blocks:
            res["block_switch"][str(bid)] = int(active is not None and bool(np.any(active[s:e + 1] == 1)))
        if res["crash"]:
            fails.append("crash")
        if res["watchdog"]:
            fails.append("watchdog: " + res["watchdog"])
        if res["processed_pct"] < 95.0:
            fails.append("processed %.1f%% < 95%%" % res["processed_pct"])
        if res["tracked_pct"] < 95.0:
            fails.append("valid poses %.1f%% < 95%%" % res["tracked_pct"])
        missing = [b for b, v in res["block_switch"].items() if not v]
        if missing:
            fails.append("no switch to cam01 inside block(s) " + ",".join("B" + b for b in missing))
        if res["false_positives"]:
            fails.append("switch to cam01 outside blocks (false positive) at frame(s) %s" % res["false_positives"])
    else:
        res.update(eval_original(a.run_dir, a.method, a.seq, gt, times))
        res["tracked_pct"] = 100.0 * res["poses"] / n
        if a.method == "sdvloam_cam1":
            if res["crash"]:
                fails.append("crash")
            if res["watchdog"]:
                fails.append("watchdog: " + res["watchdog"])
            if not res["complete"]:
                fails.append(res["status"])
            elif not a.smoke:
                ref = cam1_reference(a.root, a.seq, a.run_dir)
                res["cam1_reference"] = ref
                if len(ref) >= 3:
                    mu, sd = float(np.mean(ref)), float(np.std(ref, ddof=1))
                    if abs(res["ate_m"] - mu) > 3 * sd:
                        fails.append("cam1 ATE %.3f outside reference %.3f +- 3x%.3f (n=%d)" % (res["ate_m"], mu, sd, len(ref)))
                elif ref:
                    mu = float(np.mean(ref))
                    if abs(res["ate_m"] - mu) > 0.3 * mu:
                        warns.append("cam1 ATE %.3f differs > 30%% from reference %.3f (n=%d)" % (res["ate_m"], mu, len(ref)))
        else:
            if res["crash"]:
                warns.append("crash (expected possible for sdvloam_cam0)")
            if res["watchdog"]:
                warns.append("watchdog: " + res["watchdog"])

    res["sanity_fail"] = fails
    res["sanity_warn"] = warns
    with open(os.path.join(a.run_dir, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    fmt = lambda v: "nan" if v is None or (isinstance(v, float) and math.isnan(v)) else "%.3f" % v
    line = "%s ATE=%s RTE=%s RRE=%s tracked=%.1f%% crash=%d" % (
        a.run_dir, fmt(res.get("ate_m")), fmt(res.get("rte_pct")), fmt(res.get("rre_deg_100m")),
        res["tracked_pct"], res["crash"])
    if a.method == "multi_sdvloam":
        line += " switches=%s blocks=%s fp=%s" % (res.get("switches"), res.get("block_switch"), res.get("false_positives"))
    else:
        line += " status=%s" % res.get("status")
    print(line)
    for w in warns:
        print("  WARN: " + w)
    for f in fails:
        print("  SANITY FAIL: " + f)
    sys.exit(3 if fails else 0)


if __name__ == "__main__":
    main()
