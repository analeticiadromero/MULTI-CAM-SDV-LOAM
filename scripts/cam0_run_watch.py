#!/usr/bin/env python3
"""Live status + watchdog for ONE run of the single-camera (cam00) degradation experiment.

Runs next to the runner (run_ablation_variant.sh / run_sdvloam_original_mono.sh), without touching it:
  * every 2 s writes RUN_DIR/status.json: state, progress (% of bag time), poses emitted, age of the last
    pose (bag time), active camera, number of switches, error counts in stdout.log, wall time;
  * watchdog: (a) method that must track and exposes live poses (multi_sdvloam): > STALL s of bag time
    without a new pose -> stop the playback, mark failure; (b) wall time > TIMEOUT_FACTOR x (bag duration /
    rate) after playback start -> stop everything, mark failure. The reason goes to RUN_DIR/watchdog.txt.
Bag time is estimated from the playback start (rosbag.log creation), the -d 1 delay and the rate.
The original SDV-LOAM writes its trajectory only at shutdown, so live poses are unknown for it (null).
Exits when RUN_DIR/run_status.txt appears (runner finished).
"""
import argparse
import csv
import json
import os
import subprocess
import time

ERR_PATTERNS = {"died": "process has died", "segfault": "Segmentation fault", "fatal": "FATAL",
                "lost": "LOST", "resets": "RESETTING"}


def count_patterns(path):
    out = {k: 0 for k in ERR_PATTERNS}
    try:
        with open(path, errors="replace") as f:
            for line in f:
                for k, p in ERR_PATTERNS.items():
                    if p in line:
                        out[k] += 1
    except OSError:
        pass
    return out


def selection_state(run_dir):
    for name in ("traj_selection.csv", "selection_log.csv"):
        p = os.path.join(run_dir, name)
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    rows = list(csv.DictReader(f))
            except OSError:
                return None
            if not rows:
                return {"poses": 0, "last_ts": None, "active_cam": None, "switches": 0}
            last = rows[-1]
            try:
                return {"poses": len(rows), "last_ts": float(last["timestamp"]), "active_cam": int(last["active_cam"]),
                        "switches": sum(int(r.get("switch") or 0) for r in rows)}
            except (KeyError, ValueError):
                return {"poses": len(rows), "last_ts": None, "active_cam": None, "switches": None}
    return None


def write_json(path, data):
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1)
        os.replace(tmp, path)
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--bag-key", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--bag-duration", type=float, required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--play-delay", type=float, default=1.0)
    ap.add_argument("--stall", type=float, default=30.0)
    ap.add_argument("--timeout-factor", type=float, default=3.0)
    ap.add_argument("--period", type=float, default=2.0)
    a = ap.parse_args()

    live_poses = a.method == "multi_sdvloam"
    t0 = time.time()
    t_play = None
    watchdog = None
    killed_at = None
    status_path = os.path.join(a.run_dir, "status.json")
    timeout_wall = a.timeout_factor * a.bag_duration / a.rate

    while True:
        now = time.time()
        if not os.path.isdir(a.run_dir):
            if now - t0 > 600:
                return
            time.sleep(a.period)
            continue
        if t_play is None and os.path.exists(os.path.join(a.run_dir, "rosbag.log")):
            t_play = os.stat(os.path.join(a.run_dir, "rosbag.log")).st_mtime
            t_play = min(t_play, now)
        done = os.path.exists(os.path.join(a.run_dir, "run_status.txt"))
        bag_t = 0.0 if t_play is None else max(0.0, min(a.bag_duration, (now - t_play - a.play_delay) * a.rate))
        sel = selection_state(a.run_dir) if live_poses else None
        errs = count_patterns(os.path.join(a.run_dir, "stdout.log"))

        if done:
            state = "failed" if watchdog else "done"
        elif t_play is None:
            state = "starting"
        elif (now - t_play - a.play_delay) * a.rate < a.bag_duration:
            state = "playing"
        else:
            state = "draining"

        age = None
        if live_poses and sel is not None and t_play is not None:
            age = max(0.0, bag_t - sel["last_ts"]) if sel["last_ts"] is not None else bag_t

        # ---- watchdog
        if watchdog is None and not done and t_play is not None:
            if live_poses and state == "playing" and age is not None and age > a.stall:
                watchdog = "stall: %.1f s of bag time without a new pose" % age
            elif now - t_play > timeout_wall:
                watchdog = "timeout: %.0f s wall > %.1f x bag duration / rate" % (now - t_play, a.timeout_factor)
            if watchdog:
                with open(os.path.join(a.run_dir, "watchdog.txt"), "w") as f:
                    f.write("%s\nbag_time %.1f\nwall_since_play %.1f\n" % (watchdog, bag_t, now - t_play))
                subprocess.call(["pkill", "-INT", "-f", "rosbag play"])
                killed_at = now
        if killed_at is not None and not done and watchdog.startswith("timeout") and now - killed_at > 60:
            subprocess.call(["pkill", "-INT", "-f", "roslaunch"])
            if now - killed_at > 180:
                subprocess.call(["pkill", "-TERM", "-f", "roslaunch"])

        write_json(status_path, {
            "bag": a.bag_key, "method": a.method, "run": a.run, "state": state,
            "progress_pct": round(100.0 * bag_t / a.bag_duration, 1), "bag_time_s": round(bag_t, 1),
            "bag_duration_s": a.bag_duration,
            "poses_emitted": sel["poses"] if sel else None,
            "last_pose_age_bag_s": round(age, 1) if age is not None else None,
            "active_cam": sel["active_cam"] if sel else None,
            "switches": sel["switches"] if sel else None,
            "errors": errs, "watchdog": watchdog,
            "wall_s": round(now - t0, 1), "updated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        })
        if done:
            return
        time.sleep(a.period)


if __name__ == "__main__":
    main()
