#!/usr/bin/env python2
"""Verify a single-camera degraded bag against the original one and build its contact sheet.

Checks (exit 1 if any fails):
  - same number of messages per topic, same topic order, same bag time for every message;
  - every message that is not cam00 (/image_right, LiDAR, ...) is byte-for-byte identical (serialized);
  - cam00 outside the blocks is byte-for-byte identical; inside the blocks exactly N frames differ, with the
    same header / encoding / size / step, and the data equals the saved degraded PNG;
  - image metrics are coherent with the regime (blur: Laplacian variance drops; occlusion: measured
    coverage partial 50-60% / total >= 95%; noise: mean intensity drops).
Writes OUT_DIR/verify_<seq>_<regime>.txt and OUT_DIR/contact_sheet_<seq>_<regime>.png.

usage: verify_cam0_degraded_bag.py ORIGINAL_BAG BUILT_BAG OUT_DIR
"""
import csv, os, sys
from itertools import izip
import cv2
import numpy as np
import rosbag
import yaml

CAM0, CAM1 = '/image_left', '/image_right'
# selector thresholds of run_kitti_09_ablation.launch (minCameraImageStddev, ...GradientMean, ...LaplacianVariance)
SEL_STD, SEL_GRAD, SEL_LAP = 3.0, 1.0, 20.0


def main():
    orig, built, out_dir = sys.argv[1:4]
    sched = yaml.safe_load(open(os.path.join(out_dir, 'schedule.yaml')))
    seq = str(sched['sequence'])
    readme = open(os.path.join(out_dir, 'README_degradation.txt')).read()
    regime = [l.split(': ')[1] for l in readme.splitlines() if l.startswith('regime: ')][0]
    blocks = sched['blocks']
    in_block = set(i for b in blocks for i in range(b['start'], b['end'] + 1))
    sheet_idx = {}
    for b in blocks:
        mid = (b['start'] + b['end']) // 2
        for tag, i in (('ini-5', b['start'] - 5), ('ini', b['start']), ('meio', mid), ('fim', b['end']), ('fim+5', b['end'] + 5)):
            sheet_idx[i] = (b, tag)
    sheet = {}

    lines = []
    def log(s):
        print(s)
        lines.append(s)

    errors = []
    counts = {}
    cam0_same_out = cam0_changed_in = cam0_bad = other_same = other_diff = 0
    with rosbag.Bag(orig) as a, rosbag.Bag(built) as b:
        na, nb = a.get_message_count(), b.get_message_count()
        ta_info = a.get_type_and_topic_info()[1]
        tb_info = b.get_type_and_topic_info()[1]
        for (topa, ra, tsa), (topb, rb, tsb) in izip(a.read_messages(raw=True), b.read_messages(raw=True)):
            if topa != topb or tsa != tsb:
                errors.append('order/time mismatch at message %d' % sum(counts.values()))
                break
            i = counts.get(topa, 0)
            counts[topa] = i + 1
            if topa == CAM0:
                if i in in_block:
                    ma, mb = ra[4](), rb[4]()
                    ma.deserialize(ra[1]); mb.deserialize(rb[1])
                    png = cv2.imread(os.path.join(out_dir, 'image_0', '%06d.png' % i), cv2.IMREAD_UNCHANGED)
                    same_meta = (ma.header.stamp == mb.header.stamp and ma.header.frame_id == mb.header.frame_id and
                                 ma.encoding == mb.encoding and ma.height == mb.height and ma.width == mb.width and
                                 ma.step == mb.step and ma.is_bigendian == mb.is_bigendian)
                    if same_meta and mb.data != ma.data and png is not None and mb.data == png.tobytes():
                        cam0_changed_in += 1
                    else:
                        cam0_bad += 1
                else:
                    if ra[1] == rb[1]:
                        cam0_same_out += 1
                    else:
                        cam0_bad += 1
            else:
                if ra[1] == rb[1]:
                    other_same += 1
                else:
                    other_diff += 1
            if topa in (CAM0, CAM1) and i in sheet_idx:
                m = rb[4](); m.deserialize(rb[1])
                sheet[(topa, i)] = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width)

    log('bag %s regime %s' % (seq, regime))
    log('messages: original=%d built=%d compared=%d' % (na, nb, sum(counts.values())))
    for t in sorted(ta_info):
        ca, cb = ta_info[t].message_count, tb_info[t].message_count if t in tb_info else -1
        log('  %-26s original=%d built=%d %s' % (t, ca, cb, 'OK' if ca == cb else 'MISMATCH'))
        if ca != cb:
            errors.append('message count mismatch on %s' % t)
    if set(ta_info) != set(tb_info):
        errors.append('topic sets differ')
    if na != nb or sum(counts.values()) != na:
        errors.append('message totals differ')
    n_cam0 = counts.get(CAM0, 0)
    log('cam00: unchanged outside blocks %d/%d, changed inside blocks %d/%d (N scheduled), bad %d' % (
        cam0_same_out, n_cam0 - len(in_block), cam0_changed_in, len(in_block), cam0_bad))
    log('other topics (cam01 + LiDAR) byte-identical: %d/%d' % (other_same, other_same + other_diff))
    if cam0_bad or cam0_same_out != n_cam0 - len(in_block) or cam0_changed_in != len(in_block):
        errors.append('cam00 check failed')
    if other_diff:
        errors.append('cam01/LiDAR differ from original')

    # image metrics per block
    rows = list(csv.DictReader(open(os.path.join(out_dir, 'metrics_%s_%s.csv' % (seq, regime)))))
    log('metrics per block (median over the block):')
    for bl in blocks:
        r = [x for x in rows if int(x['block_id']) == bl['id']]
        f = lambda k: np.array([float(x[k]) for x in r])
        lap_ratio = np.median(f('deg_lap_var') / f('orig_lap_var'))
        mean_ratio = np.median(f('deg_mean') / f('orig_mean'))
        below = np.mean((f('deg_stddev') < SEL_STD) | (f('deg_grad_mean') < SEL_GRAD) | (f('deg_lap_var') < SEL_LAP))
        s = 'B%d [%d-%d] n=%d  lap_var %.0f->%.0f (x%.3f)  mean %.1f->%.1f (x%.3f)  grad %.1f->%.1f  std %.1f->%.1f  below_selector_thr=%.0f%%' % (
            bl['id'], bl['start'], bl['end'], len(r), np.median(f('orig_lap_var')), np.median(f('deg_lap_var')), lap_ratio,
            np.median(f('orig_mean')), np.median(f('deg_mean')), mean_ratio, np.median(f('orig_grad_mean')),
            np.median(f('deg_grad_mean')), np.median(f('orig_stddev')), np.median(f('deg_stddev')), 100 * below)
        ok = True
        if regime == 'blur':
            ok = lap_ratio < 0.5
        elif regime == 'occlusion':
            cov = np.array([float(x['coverage']) for x in r])
            s += '  coverage %.3f (%s)' % (np.median(cov), bl['occlusion'])
            ok = (0.50 <= cov.min() and cov.max() <= 0.60) if bl['occlusion'] == 'partial' else cov.min() >= 0.95
        else:
            ok = mean_ratio < 0.4
        log('  ' + s + ('  OK' if ok else '  INCOHERENT'))
        if not ok:
            errors.append('metrics incoherent in block %d' % bl['id'])

    # contact sheet: rows = [ini-5, ini, meio, fim, fim+5] of each block, columns = cam00 | cam01
    sc = 0.5
    tiles = []
    for i in sorted(sheet_idx):
        bl, tag = sheet_idx[i]
        pair = []
        for t, name in ((CAM0, 'cam00'), (CAM1, 'cam01')):
            im = cv2.cvtColor(cv2.resize(sheet[(t, i)], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
            deg = t == CAM0 and i in in_block
            txt = '%s  B%d %s  f%d  %s' % (name, bl['id'], tag, i, 'DEGRADADA' if deg else 'original')
            cv2.rectangle(im, (0, 0), (im.shape[1], 22), (0, 0, 0), -1)
            cv2.putText(im, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if deg else (255, 255, 255), 1, cv2.LINE_AA)
            pair.append(im)
        tiles.append(np.hstack([pair[0], np.full((pair[0].shape[0], 6, 3), 255, np.uint8), pair[1]]))
        tiles.append(np.full((4, tiles[-1].shape[1], 3), 255, np.uint8))
    png = os.path.join(out_dir, 'contact_sheet_%s_%s.png' % (seq, regime))
    cv2.imwrite(png, np.vstack(tiles))
    log('contact sheet: %s' % png)

    log('RESULT: %s' % ('PASS' if not errors else 'FAIL: ' + '; '.join(errors)))
    open(os.path.join(out_dir, 'verify_%s_%s.txt' % (seq, regime)), 'w').write('\n'.join(lines) + '\n')
    sys.exit(0 if not errors else 1)


if __name__ == '__main__':
    main()
