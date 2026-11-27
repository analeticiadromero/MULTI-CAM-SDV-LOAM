#!/usr/bin/env python2
"""Single-camera degradation experiment: copy an original KITTI bag, degrading ONLY /image_left (cam00)
inside the scheduled blocks. Every other message (cam01, LiDAR, ...) is copied untouched; for cam00 only
msg.data is replaced (encoding, size, header and bag time are kept).

Outputs (OUT_DIR must not exist):
  <OUT_BAG>                                   degraded bag
  OUT_DIR/image_0/<idx>.png                   degraded frames only
  OUT_DIR/image_0/manifest_degradation_image_0.csv   per-frame manifest (same layout as DEGRADADOS_v2)
  OUT_DIR/labels_<seq>_<regime>.csv          frame_idx, stamp, degraded, block_id  (ground truth)
  OUT_DIR/metrics_<seq>_<regime>.csv         image metrics of each degraded frame, original vs degraded
  OUT_DIR/schedule.yaml, OUT_DIR/degradation_params.yaml (copies), OUT_DIR/README_degradation.txt

usage: make_cam0_degraded_bag.py ORIGINAL_BAG SCHEDULE_YAML PARAMS_YAML REGIME OUT_BAG OUT_DIR
REGIME: blur | occlusion | noise
"""
import csv, os, shutil, sys, zlib
import cv2
import numpy as np
import rosbag
import yaml

TOPIC = '/image_left'


def seed_of(seq, regime, frame):
    return zlib.crc32('%s|%s|%d' % (seq, regime, frame)) & 0xffffffff


def image_quality(img):
    """Same metrics as computeImageQuality() in src/system/ActiveCameraSelector.h."""
    mean, std = cv2.meanStdDev(img)
    gx = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 1, 0, ksize=3))
    gy = cv2.convertScaleAbs(cv2.Sobel(img, cv2.CV_16S, 0, 1, ksize=3))
    grad = cv2.addWeighted(gx, 0.5, gy, 0.5, 0.0)
    lap = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
    return float(mean[0][0]), float(std[0][0]), float(cv2.mean(grad)[0]), float(lap.std() ** 2)


def motion_kernel(length, angle_deg):
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((length - 1) / 2.0, (length - 1) / 2.0), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    return k / k.sum()


def occlusion_layer(shape, coverage, p, seed):
    """Static blob mask (alpha in [0,1]) and dark low-texture fill for one block."""
    h, w = shape
    rng = np.random.RandomState(seed)
    gr, gc = p['field_grid']
    field = cv2.resize(rng.rand(gr, gc).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    field = cv2.GaussianBlur(field, (0, 0), p['field_sigma_px'])
    thr = np.percentile(field, 100.0 * (1.0 - coverage))
    hard = (field >= thr).astype(np.float32)
    alpha = np.clip(cv2.GaussianBlur(hard, (0, 0), p['edge_sigma_px']), 0.0, 1.0)
    tex = cv2.GaussianBlur(rng.randn(h, w).astype(np.float32), (0, 0), p['fill_texture_sigma_px'])
    tex = tex / (np.abs(tex).max() + 1e-9)
    fill = p['fill_mean'] + p['fill_texture_amp'] * tex
    return alpha, fill


def main():
    orig, sched_path, params_path, regime, out_bag, out_dir = sys.argv[1:7]
    assert regime in ('blur', 'occlusion', 'noise'), regime
    for p in (out_bag, out_dir):
        if os.path.exists(p):
            sys.exit('output exists: %s' % p)
    sched = yaml.safe_load(open(sched_path))
    params = yaml.safe_load(open(params_path))
    seq = str(sched['sequence'])
    blocks = sched['blocks']
    block_of = {}
    for b in blocks:
        for i in range(b['start'], b['end'] + 1):
            assert i not in block_of, 'overlapping blocks'
            block_of[i] = b

    os.makedirs(os.path.join(out_dir, 'image_0'))
    shutil.copy(sched_path, os.path.join(out_dir, 'schedule.yaml'))
    shutil.copy(params_path, os.path.join(out_dir, 'degradation_params.yaml'))

    rp = params[regime]
    kernel = motion_kernel(rp['kernel_length_px'], rp['angle_deg']) if regime == 'blur' else None
    occ_cache = {}

    labels, manifest, metrics = [], [], []
    n_cam0 = n_written = n_degraded = 0
    with rosbag.Bag(orig) as src, rosbag.Bag(out_bag, 'w') as dst:
        for topic, msg, t in src.read_messages():
            if topic == TOPIC:
                i = n_cam0
                n_cam0 += 1
                b = block_of.get(i)
                stamp = msg.header.stamp.to_sec()
                labels.append((i, '%.9f' % stamp, 1 if b else 0, b['id'] if b else 0))
                manifest.append((i, 1 if b else 0, b['id'] if b else 0))
                if b is not None:
                    assert msg.encoding == 'mono8' and msg.step == msg.width, 'unexpected encoding'
                    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width)
                    cov = ''
                    if regime == 'blur':
                        out = cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT)
                    elif regime == 'occlusion':
                        if b['id'] not in occ_cache:
                            c = rp['partial_coverage'] if b['occlusion'] == 'partial' else rp['total_coverage']
                            occ_cache[b['id']] = occlusion_layer(img.shape, c, rp, seed_of(seq, regime, b['start']))
                        alpha, fill = occ_cache[b['id']]
                        out = np.clip(np.rint(alpha * fill + (1.0 - alpha) * img), 0, 255).astype(np.uint8)
                        cov = '%.4f' % float((alpha > 0.5).mean())
                    else:
                        rng = np.random.RandomState(seed_of(seq, regime, i))
                        dark = 255.0 * rp['gain'] * np.power(img / 255.0, rp['gamma'])
                        noisy = rng.poisson(dark).astype(np.float64) + rng.normal(0.0, rp['gaussian_sigma'], img.shape)
                        out = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
                    out = np.ascontiguousarray(out)
                    assert out.shape == img.shape and out.dtype == np.uint8
                    new = out.tobytes()
                    assert new != msg.data, 'degraded frame %d identical to original' % i
                    msg.data = new
                    cv2.imwrite(os.path.join(out_dir, 'image_0', '%06d.png' % i), out)
                    q0, q1 = image_quality(img), image_quality(out)
                    metrics.append((i, b['id'], b.get('occlusion', '') if regime == 'occlusion' else '') + q0 + q1 + (cov,))
                    n_degraded += 1
            dst.write(topic, msg, t)
            n_written += 1

    exp = sched.get('expected_frames')
    assert exp is None or n_cam0 == exp, 'cam00 has %d frames, schedule expects %d' % (n_cam0, exp)
    assert n_degraded == len(block_of), 'degraded %d != scheduled %d' % (n_degraded, len(block_of))

    with open(os.path.join(out_dir, 'labels_%s_%s.csv' % (seq, regime)), 'w') as f:
        w = csv.writer(f)
        w.writerow(['frame_idx', 'stamp', 'degraded', 'block_id'])
        w.writerows(labels)
    with open(os.path.join(out_dir, 'image_0', 'manifest_degradation_image_0.csv'), 'w') as f:
        w = csv.writer(f)
        w.writerow(['camera', 'index', 'filename', 'degraded', 'effect', 'block_id'])
        for i, d, bid in manifest:
            w.writerow(['image_0', i, '%06d.png' % i, d, regime if d else '', bid])
    with open(os.path.join(out_dir, 'metrics_%s_%s.csv' % (seq, regime)), 'w') as f:
        w = csv.writer(f)
        w.writerow(['frame_idx', 'block_id', 'occlusion_type',
                    'orig_mean', 'orig_stddev', 'orig_grad_mean', 'orig_lap_var',
                    'deg_mean', 'deg_stddev', 'deg_grad_mean', 'deg_lap_var', 'coverage'])
        for r in metrics:
            w.writerow([r[0], r[1], r[2]] + ['%.4f' % v for v in r[3:11]] + [r[11]])
    with open(os.path.join(out_dir, 'README_degradation.txt'), 'w') as f:
        f.write('Single-camera degradation (cam00 = %s only)\n' % TOPIC)
        f.write('source bag: %s\noutput bag: %s\nsequence: %s\nregime: %s\n' % (orig, out_bag, seq, regime))
        f.write('cam00 frames: %d\ndegraded frames: %d\nmessages written: %d\n' % (n_cam0, n_degraded, n_written))
        f.write('blocks: %s\nparams: %s\n' % (blocks, rp))
        f.write('seed: crc32("<seq>|<regime>|<frame>") (occlusion: frame = block start)\n')
    print('seq %s regime %s: cam00 frames=%d degraded=%d messages=%d' % (seq, regime, n_cam0, n_degraded, n_written))


if __name__ == '__main__':
    main()
