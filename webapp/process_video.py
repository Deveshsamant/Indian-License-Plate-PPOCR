"""Offline traffic analysis of a video file -> annotated video + CSV/JSON vehicle report.

Examples
    .venv\\Scripts\\python process_video.py traffic.mp4
    .venv\\Scripts\\python process_video.py traffic.mp4 --limit 50 --step 0.1 ^
        --calib "100,620 1180,620 900,300 380,300" --calib-size 7 20

--calib   4 image points (x,y in the ORIGINAL video resolution) of a rectangle on the road, in the order
          near-left, near-right, far-right, far-left;  --calib-size  its real width and length in metres.
          Without calibration, speeds are rough estimates from vehicle size (marked '~').
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lpr_engine import PlateReader  # noqa: E402
from traffic_engine import TrafficSession, VehicleDetector  # noqa: E402


def draw(frame, result, limit, scale):
    for tr in result['tracks']:
        x1, y1, x2, y2 = [int(v / scale) for v in tr['box']]
        over = tr['speed'] is not None and not tr['approx'] and limit and tr['speed'] > limit
        color = (68, 68, 239) if tr['violation'] or over else (94, 197, 34) if tr['confirmed'] else (21, 204, 250)
        pts = np.array([[p[0] / scale, p[1] / scale] for p in tr['trail']], np.int32)
        if len(pts) > 1:
            cv2.polylines(frame, [pts], False, color, 2)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        parts = [f"#{tr['id']}"]
        if tr['plate'] and (tr['confirmed'] or tr['plate_conf'] >= 0.5):
            parts.append(tr['plate'] + ('' if tr['confirmed'] else '?'))
        if tr['speed'] is not None:
            parts.append(f"{'~' if tr['approx'] else ''}{tr['speed']:.0f} km/h")
        label = '  '.join(parts)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ly = y1 - 8 if y1 > th + 12 else y2 + th + 8
        cv2.rectangle(frame, (x1, ly - th - 6), (x1 + tw + 8, ly + 4), color, -1)
        cv2.putText(frame, label, (x1 + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    s = result['stats']
    banner = f"vehicles {s['vehicles']}   on screen {s['on_screen']}   {'calibrated' if s['calibrated'] else 'uncalibrated (~ speeds)'}"
    cv2.rectangle(frame, (0, 0), (len(banner) * 11 + 20, 34), (20, 20, 20), -1)
    cv2.putText(frame, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def add_event(vehicles, ev):
    """Fold an engine event into the per-vehicle report (a 'merge' joins a re-identified vehicle to its old row)."""
    if ev['kind'] == 'merge':
        alias = vehicles.pop(ev['alias'], {})
        vehicles[ev['id']] = {**alias, **vehicles.get(ev['id'], {}), 'id': ev['id']}
        return
    vehicles.setdefault(ev['id'], {}).update({k: v for k, v in ev.items() if v is not None})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('video')
    ap.add_argument('--out', help='annotated output video (default: <video>_annotated.mp4)')
    ap.add_argument('--limit', type=float, default=None, help='speed limit in km/h')
    ap.add_argument('--step', type=float, default=0.1, help='analyse one frame every STEP seconds (default 0.1)')
    ap.add_argument('--calib', help='"x,y x,y x,y x,y" road rectangle in original pixels')
    ap.add_argument('--calib-size', nargs=2, type=float, metavar=('WIDTH_M', 'LENGTH_M'), default=(3.5, 10))
    ap.add_argument('--model', default='PP-OCRv5', choices=['PP-OCRv5', 'PP-OCRv4'])
    ap.add_argument('--max-width', type=int, default=1280, help='frames are resized to this width for analysis')
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f'Cannot open {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scale = min(1.0, args.max_width / W)
    every = max(1, round(args.step * fps))
    base = os.path.splitext(args.out or args.video)[0].replace('_annotated', '')
    out_path = args.out or base + '_annotated.mp4'

    print('Loading models ...')
    models = os.path.join(HERE, 'models')
    sess = TrafficSession(VehicleDetector(os.path.join(models, 'PP-YOLOE-S_vehicle.onnx')), PlateReader(models, args.model))
    cfg = {'mode': 'analysis', 'speed_limit': args.limit, 'model': args.model}
    if args.calib:
        pts = [[float(v) * scale for v in p.split(',')] for p in args.calib.split()]
        assert len(pts) == 4, '--calib needs exactly 4 points'
        cfg['calibration'] = {'points': pts, 'width_m': args.calib_size[0], 'length_m': args.calib_size[1]}
    sess.configure(cfg)

    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps / every, (W, H))
    vehicles, last, f, t0 = {}, None, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f % every == 0:
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
            last = sess.process(small, f / fps)
            for ev in last['events']:
                add_event(vehicles, ev)
            draw(frame, last, args.limit, scale)
            writer.write(frame)
            done = f / max(n_frames, 1)
            sys.stdout.write(f"\r  {100 * done:5.1f}%  t={f / fps:6.1f}s  vehicles={last['stats']['vehicles']}  "
                             f"{(f / fps) / max(time.time() - t0, 1e-6):.2f}x real time"); sys.stdout.flush()
        f += 1
    if last is not None:                                    # close the remaining tracks
        for ev in sess.process(np.zeros_like(small), f / fps + 5)['events']:
            add_event(vehicles, ev)
    writer.release(); sess.close()

    rows = sorted(vehicles.values(), key=lambda r: r['id'])
    with open(base + '_vehicles.csv', 'w', newline='', encoding='utf-8') as fh:
        cols = ['id', 'type', 'plate', 'confirmed', 'plate_conf', 'median_speed', 'max_speed', 'approx', 'violation',
                'violation_speed', 't_first', 't_last']
        w = csv.DictWriter(fh, cols, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    with open(base + '_vehicles.json', 'w', encoding='utf-8') as fh:
        json.dump([{k: v for k, v in r.items() if k not in ('snapshot', 'plate_img')} for r in rows], fh, indent=1)
    print(f'\nDone in {time.time() - t0:.0f}s: {len(rows)} vehicles, '
          f"{sum(1 for r in rows if r.get('confirmed'))} plates confirmed, {sum(1 for r in rows if r.get('violation'))} over the limit")
    print('  video :', out_path); print('  report:', base + '_vehicles.csv', '/', base + '_vehicles.json')


if __name__ == '__main__':
    main()
