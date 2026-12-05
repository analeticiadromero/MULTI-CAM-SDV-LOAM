#!/usr/bin/env python3
"""Monitor of the single-camera (cam00) degradation experiment.
Table of every run (live status.json + final metrics.json) and, per bag/method, ATE mean +- std over the
complete runs, CV and outliers (ATE > 2x median of the configuration, once it has >= 3 runs).
usage: cam0_monitor.py [--root ROOT] [--bag BAGKEY] [--summary-only]
"""
import argparse
import glob
import json
import math
import os

import numpy as np

METHODS = ["sdvloam_cam0", "sdvloam_cam1", "multi_sdvloam"]


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def f(v, nd=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return ("%." + str(nd) + "f") % v if isinstance(v, float) else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/e/ANA/KITTI/RESULTADOS_v2/cam0_degradation")
    ap.add_argument("--bag", default="*")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()

    runs = []
    for d in glob.glob(os.path.join(a.root, a.bag, "*", "run_*")):
        bag, method, run = d.split(os.sep)[-3:]
        runs.append((bag, METHODS.index(method) if method in METHODS else 9, int(run.split("_")[1]), method, d))
    runs.sort()

    if not a.summary_only:
        print("%-16s %-14s %4s %-9s %6s %6s %6s %4s %4s %-22s %7s %7s %-8s %s" % (
            "bag", "method", "run", "state", "prog%", "poses", "age_s", "cam", "sw", "errors(died/lost/reset)",
            "ATE", "track%", "wall_min", "notes"))
        for bag, _, k, method, d in runs:
            st = load(os.path.join(d, "status.json")) or {}
            me = load(os.path.join(d, "metrics.json")) or {}
            e = st.get("errors", {})
            notes = []
            if st.get("watchdog"):
                notes.append("WATCHDOG")
            if me.get("sanity_fail"):
                notes.append("SANITY: " + "; ".join(me["sanity_fail"]))
            if me.get("status") and me.get("status") != "OK":
                notes.append(me["status"].split(":")[0])
            if me.get("false_positives"):
                notes.append("FP %s" % me["false_positives"])
            print("%-16s %-14s %4d %-9s %6s %6s %6s %4s %4s %-22s %7s %7s %-8s %s" % (
                bag, method, k, st.get("state", "?"), f(st.get("progress_pct"), 1), f(st.get("poses_emitted")),
                f(st.get("last_pose_age_bag_s"), 1), f(st.get("active_cam")), f(st.get("switches")),
                "%s/%s/%s" % (e.get("died", "-"), e.get("lost", "-"), e.get("resets", "-")),
                f(me.get("ate_m"), 3), f(me.get("tracked_pct"), 1), f(st.get("wall_s", 0) / 60.0, 1), " | ".join(notes)))
        print()

    groups = {}
    for bag, _, k, method, d in runs:
        me = load(os.path.join(d, "metrics.json"))
        if me is None:
            continue
        g = groups.setdefault((bag, method), {"n": 0, "ate": [], "rte": [], "track": [], "incomplete": 0, "crash": 0, "runs": []})
        g["n"] += 1
        g["track"].append(me.get("tracked_pct", float("nan")))
        g["crash"] += me.get("crash", 0)
        ate = me.get("ate_m", float("nan"))
        if ate is None or math.isnan(ate):
            g["incomplete"] += 1
        else:
            g["ate"].append(ate)
            g["rte"].append(me.get("rte_pct", float("nan")))
            g["runs"].append((k, ate))
    print("%-16s %-14s %3s %-17s %-15s %8s %5s %5s %s" % ("bag", "method", "n", "ATE m (mean+-std)", "RTE % (mean+-std)",
                                                         "track%", "CV%", "inc/crash", "outliers"))
    for (bag, method), g in sorted(groups.items(), key=lambda x: (x[0][0], METHODS.index(x[0][1]) if x[0][1] in METHODS else 9)):
        ate = np.array(g["ate"])
        ms = lambda v: ("%.3f+-%.3f" % (np.mean(v), np.std(v, ddof=1))) if len(v) > 1 else ("%.3f" % v[0] if len(v) else "-")
        cv = 100 * np.std(ate, ddof=1) / np.mean(ate) if len(ate) > 1 else float("nan")
        out = []
        if len(ate) >= 3:
            med = np.median(ate)
            out = ["run_%d=%.2f" % (k, v) for k, v in g["runs"] if v > 2 * med]
        print("%-16s %-14s %3d %-17s %-15s %8s %5s %5s %s" % (bag, method, g["n"], ms(ate), ms(np.array(g["rte"])),
                                                           f(float(np.nanmean(g["track"])), 1), f(cv, 1),
                                                           "%d/%d" % (g["incomplete"], g["crash"]), " ".join(out)))


if __name__ == "__main__":
    main()
