"""Real-time traffic analysis: multi-vehicle detection, tracking, number-plate reading and speed estimation.

    frame ──► PP-YOLOE-S_vehicle (ONNX) ──► ByteTrack-style tracker ──► per-track speed (calibrated homography
                                                                       or size-based approximation)
                                                │
                                                └──► plate jobs (vehicle crops) ──► PlateReader (text det + fine-tuned
                                                     recogniser) ──► per-character voting across frames

All timestamps are *media* time in seconds (video time or capture time), so speeds stay correct even when
processing is slower than real time.
"""
from __future__ import annotations

import base64
import queue
import threading
import time
from collections import Counter, defaultdict, deque

import cv2
import numpy as np

from lpr_engine import PLATE_RE, PlateReader, _run, _session

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------------------------- detection
class VehicleDetector:
    """PP-YOLOE-S trained on traffic footage (single class 'vehicle'); NMS is inside the ONNX graph."""

    def __init__(self, onnx_path: str, conf: float = 0.25):
        self.onnx_path, self.conf = onnx_path, conf
        self.sess = _session(onnx_path)
        self.inp = 'image'
        self(np.zeros((360, 640, 3), np.uint8))          # warm-up

    def __call__(self, img):
        h, w = img.shape[:2]
        x = cv2.resize(img, (640, 640), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
        out = _run(self, {'image': x, 'scale_factor': np.array([[640 / h, 640 / w]], np.float32)}, priority=True)[0]
        out = out[out[:, 1] >= self.conf]
        boxes = out[:, 2:6].copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        keep = ((boxes[:, 2] - boxes[:, 0]) >= 12) & ((boxes[:, 3] - boxes[:, 1]) >= 12)
        return boxes[keep], out[keep, 1]


# ----------------------------------------------------------------------------------------------- tracking
def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy_match(iou, thresh):
    pairs, used_r, used_c = [], set(), set()
    if iou.size:
        for flat in np.argsort(-iou, axis=None):
            r, c = divmod(int(flat), iou.shape[1])
            if iou[r, c] < thresh:
                break
            if r not in used_r and c not in used_c:
                pairs.append((r, c)); used_r.add(r); used_c.add(c)
    return pairs, [r for r in range(iou.shape[0]) if r not in used_r], [c for c in range(iou.shape[1]) if c not in used_c]


class Track:
    def __init__(self, tid, box, score, t):
        self.id, self.box, self.score = tid, np.asarray(box, float), float(score)
        self.vel = np.zeros(4)
        self.t_first = self.t_last = t
        self.hits = 1
        self.path = deque(maxlen=90)                      # (t, ground_x, ground_y) in image pixels (for the trail)
        self.path.append((t, *self.ground_point()))
        self.spath = deque(maxlen=90)                     # same, but only when the box is fully inside the frame
        self.speed = None; self.speed_approx = True; self.max_speed = None; self.speeds = []
        self.over_since = None; self.violation = False; self.violation_speed = None
        self.reads = []                                   # (text, conf, valid)
        self.plate = None; self.plate_conf = 0.0; self.confirmed = False
        self.last_read_t = -1e9; self.pending = False
        self.snapshot = None; self.snapshot_area = 0; self.plate_img = None
        self.announced = False

    @property
    def median_speed(self):
        return float(np.median(self.speeds)) if self.speeds else None

    def ground_point(self):
        return (self.box[0] + self.box[2]) / 2, self.box[3]   # bottom-centre = where the vehicle touches the road

    def predict(self, t):
        return self.box + self.vel * max(0.0, min(t - self.t_last, 0.5))

    def update(self, box, score, t, size=None):
        dt = max(t - self.t_last, 1e-3)
        box = np.asarray(box, float)
        v = (box - self.box) / dt
        self.vel = v if self.hits == 1 else 0.7 * self.vel + 0.3 * v
        self.box, self.score, self.t_last = box, float(score), t
        self.hits += 1
        self.path.append((t, *self.ground_point()))
        if size is not None:                              # a box cut by the frame edge moves slower than the car
            W, H = size; m = 3
            if box[0] > m and box[1] > m and box[2] < W - 1 - m and box[3] < H - 1 - m:
                self.spath.append((t, *self.ground_point(), box[2] - box[0], box[3] - box[1], (box[0] + box[2]) / 2))


class Tracker:
    """ByteTrack-style: match confident detections first, then use low-confidence ones to keep existing tracks."""

    def __init__(self, high=0.45, low=0.25, iou_thresh=0.25, max_lost_s=1.0, min_hits=2):
        self.high, self.low, self.iou_thresh, self.max_lost_s, self.min_hits = high, low, iou_thresh, max_lost_s, min_hits
        self.tracks, self.next_id, self.finished = [], 1, []

    def update(self, boxes, scores, t, size=None):
        hi, lo = scores >= self.high, (scores >= self.low) & (scores < self.high)
        pred = np.array([tr.predict(t) for tr in self.tracks]) if self.tracks else np.zeros((0, 4))
        pairs, un_t, un_d = greedy_match(iou_matrix(pred, boxes[hi]), self.iou_thresh)
        hi_idx = np.where(hi)[0]
        for r, c in pairs:
            self.tracks[r].update(boxes[hi_idx[c]], scores[hi_idx[c]], t, size)
        lo_idx = np.where(lo)[0]
        pairs2, _, _ = greedy_match(iou_matrix(pred[un_t], boxes[lo_idx]) if un_t else np.zeros((0, 0)), 0.4)
        for r, c in pairs2:
            self.tracks[un_t[r]].update(boxes[lo_idx[c]], scores[lo_idx[c]], t, size)
        for c in un_d:
            self.tracks.append(Track(self.next_id, boxes[hi_idx[c]], scores[hi_idx[c]], t)); self.next_id += 1
        alive = []
        for tr in self.tracks:
            if t - tr.t_last > self.max_lost_s:
                if tr.hits >= self.min_hits:
                    self.finished.append(tr)
            else:
                alive.append(tr)
        self.tracks = alive
        return [tr for tr in self.tracks if tr.hits >= self.min_hits and tr.t_last == t]


# ----------------------------------------------------------------------------------------------- speed
def theil_sen(t, y, min_dt=0.15):
    """Robust slope: median of pairwise slopes (ignores occasional bad boxes, e.g. partial occlusion)."""
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt >= min_dt
    if not ok.any():
        return float(np.polyfit(t, y, 1)[0])
    return float(np.median((y[j] - y[i])[ok] / dt[ok]))


class SpeedEstimator:
    """Calibrated: 4 image points of a road rectangle -> real-world metres via a homography (accurate).
    Uncalibrated: pinhole-camera estimate - distance = focal * real vehicle width / box width (assumed field of
    view and vehicle size), which also captures motion towards/away from the camera (rough, shown as '≈')."""

    WINDOW_S, MAX_WINDOW_S, MIN_SPAN_S = 1.0, 3.0, 0.4

    def __init__(self, fov_deg: float = 65.0):
        self.H = None
        self.fov_deg = fov_deg
        self.img_w = None

    def calibrate(self, points, width_m, length_m):
        if not points:
            self.H = None; return
        src = np.float32(points)
        dst = np.float32([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]])
        self.H = cv2.getPerspectiveTransform(src, dst)

    def _world(self, pts):
        return cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def update(self, tr: Track):
        if not tr.spath or tr.spath[-1][0] != tr.path[-1][0]:
            return                                        # vehicle currently touching the frame edge
        now = tr.spath[-1][0]
        # window adapts to the frame rate: ~1 s at high fps, up to 3 s when frames arrive slowly
        gaps = np.diff([p[0] for p in list(tr.spath)[-6:]])
        window = min(self.MAX_WINDOW_S, max(self.WINDOW_S, 4 * float(np.median(gaps)) if len(gaps) else 0))
        pts = [p for p in tr.spath if now - p[0] <= window]
        if len(pts) < 2 or pts[-1][0] - pts[0][0] < self.MIN_SPAN_S:
            return
        ts = np.array([p[0] for p in pts]); xy = np.array([[p[1], p[2]] for p in pts])
        if self.H is not None:
            w = self._world(xy)
        else:
            if len(pts) < 5 or ts[-1] - ts[0] < 0.8 or not self.img_w or np.median([p[3] for p in pts]) < 45:
                return                                    # too little / too small to estimate without calibration
            bw = np.array([p[3] for p in pts]); bh = np.array([p[4] for p in pts]); cx = np.array([p[5] for p in pts])
            ratio = float(np.median(bw / np.maximum(bh, 1)))
            ref_m = 4.3 if ratio > 1.6 else (0.8 if ratio < 0.75 else 1.75)   # side view / two-wheeler / car front-rear
            f = (self.img_w / 2) / np.tan(np.radians(self.fov_deg) / 2)
            Z = f * ref_m / np.maximum(bw, 1)                                  # distance from the camera (m)
            X = (cx - self.img_w / 2) * Z / f                                   # lateral offset (m)
            w = np.stack([X, Z], 1)
        vx, vy = theil_sen(ts, w[:, 0]), theil_sen(ts, w[:, 1])
        mps, approx = float(np.hypot(vx, vy)), self.H is None
        kmh = mps * 3.6
        if kmh > 250:                                     # tracking glitch, ignore
            return
        a = 0.3 if self.H is not None else 0.15           # smooth uncalibrated estimates harder
        tr.speed = kmh if tr.speed is None else (1 - a) * tr.speed + a * kmh
        tr.speed_approx = approx
        tr.speeds.append(tr.speed)
        tr.max_speed = max(tr.max_speed or 0, tr.speed)


# ----------------------------------------------------------------------------------------------- plate voting
def vote_plate(reads):
    """Per-character majority over all reads of the most common length (valid-format reads count fully)."""
    if not reads:
        return None, 0.0, False
    by_len = defaultdict(float)
    for text, conf, valid in reads:
        by_len[len(text)] += conf * (1.0 if valid else 0.3)
    L = max(by_len, key=by_len.get)
    same = [(t, c, v) for t, c, v in reads if len(t) == L]
    chars, agree = [], []
    for i in range(L):
        votes = defaultdict(float)
        for t, c, v in same:
            votes[t[i]] += c * (1.0 if v else 0.3)
        ch = max(votes, key=votes.get)
        chars.append(ch); agree.append(votes[ch] / sum(votes.values()))
    plate = ''.join(chars)
    valid = bool(PLATE_RE.match(plate))
    conf = float(np.mean(agree) * np.mean([c for _, c, _ in same]))
    return plate, conf, valid


def jpeg_b64(img, max_side=320, quality=80):
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return 'data:image/jpeg;base64,' + base64.b64encode(buf).decode() if ok else None


# ----------------------------------------------------------------------------------------------- session
class TrafficSession:
    """One video stream. mode='live': plate reading runs in a background thread (smooth frame rate);
    mode='analysis': plate reading runs inline (deterministic, every frame fully processed)."""

    MIN_LOG_HITS = 4                                      # a vehicle is counted/logged after 4 detections
    MIN_READ_W = 80                                       # px: narrower vehicles never show a readable plate

    def __init__(self, detector: VehicleDetector, reader: PlateReader):
        self.detector, self.reader = detector, reader
        self.tracker, self.speed = Tracker(), SpeedEstimator()
        self.limit = None; self.model = reader.default; self.mode = 'live'
        self.reads_per_frame = 2
        self.jobs, self.done = queue.Queue(maxsize=3), queue.Queue()
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self._work, daemon=True); self.worker.start()
        self.frames = 0; self.t_start = time.time(); self.proc_times = deque(maxlen=30)
        self.counted = set()

    # ---- configuration from the client
    def configure(self, cfg: dict):
        if 'speed_limit' in cfg:
            self.limit = float(cfg['speed_limit']) if cfg['speed_limit'] else None
        if 'model' in cfg and cfg['model'] in self.reader.recognizers:
            self.model = cfg['model']
        if 'mode' in cfg and cfg['mode'] in ('live', 'analysis'):
            self.mode = cfg['mode']
        if cfg.get('fov_deg'):
            self.speed.fov_deg = float(cfg['fov_deg'])
        if 'calibration' in cfg:
            c = cfg['calibration'] or {}
            self.speed.calibrate(c.get('points'), float(c.get('width_m', 3.5)), float(c.get('length_m', 10)))
        if cfg.get('reset'):
            self.tracker = Tracker(); self.counted = set()

    def close(self):
        self.stop.set()

    # ---- plate reading
    def _read(self, crop):
        r = self.reader.read(crop, self.model)
        plate_img = None
        if r.plate and r.box:
            x1, y1, x2, y2 = [int(v) for v in r.box]
            plate_img = crop[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4]
        return r, plate_img

    def _work(self):
        while not self.stop.is_set():
            try:
                tid, crop = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.done.put((tid, *self._read(crop)))
            except Exception as e:                     # never kill the worker
                print('[traffic] plate read failed:', e)
                self.done.put((tid, None, None))

    def _apply_read(self, tr, res, plate_img):
        tr.pending = False
        if res is None or not res.plate:
            return
        tr.reads.append((res.plate, res.confidence, res.valid_format))
        plate, conf, valid = vote_plate(tr.reads)
        tr.plate, tr.plate_conf = plate, conf
        n_same = sum(1 for t, _, _ in tr.reads if len(t) == len(plate))
        if valid and len(plate) >= 7 and (n_same >= 2 and conf >= 0.6 or res.confidence >= 0.97 and res.valid_format):
            tr.confirmed = True
        if plate_img is not None and plate_img.size and (tr.plate_img is None or res.valid_format):
            tr.plate_img = jpeg_b64(plate_img, 240, 90)

    @staticmethod
    def _crop(frame, box):
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        pw, ph = 0.06 * (x2 - x1), 0.06 * (y2 - y1)
        c = frame[int(max(0, y1 - ph)):int(min(h, y2 + ph)), int(max(0, x1 - pw)):int(min(w, x2 + pw))].copy()
        long = max(c.shape[:2])
        if long < 640:                                    # small vehicles: upscale so the plate text is readable
            s = 640 / long
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        return c

    # ---- main per-frame step
    def process(self, frame, t):
        t0 = time.perf_counter()
        index = {tr.id: tr for tr in self.tracker.tracks}
        while not self.done.empty():                     # results from the background reader
            tid, res, plate_img = self.done.get()
            if tid in index:
                self._apply_read(index[tid], res, plate_img)
        boxes, scores = self.detector(frame)
        t_det = time.perf_counter()
        visible = self.tracker.update(boxes, scores, t, (frame.shape[1], frame.shape[0]))
        events = []
        self.speed.img_w = frame.shape[1]
        for tr in visible:
            self.speed.update(tr)
            area = (tr.box[2] - tr.box[0]) * (tr.box[3] - tr.box[1])
            if area > tr.snapshot_area:                   # keep the biggest (closest) view of the vehicle
                tr.snapshot_area, tr.snapshot = area, jpeg_b64(frame[int(tr.box[1]):int(tr.box[3]), int(tr.box[0]):int(tr.box[2])])
            if self.limit and tr.speed is not None and not tr.speed_approx:   # enforce limits only when calibrated
                if tr.speed > self.limit:
                    tr.over_since = tr.over_since if tr.over_since is not None else t
                    if not tr.violation and t - tr.over_since >= 0.5:
                        tr.violation, tr.violation_speed = True, tr.speed
                        events.append(self._event(tr, 'violation'))
                else:
                    tr.over_since = None
            if tr.hits >= self.MIN_LOG_HITS:
                self.counted.add(tr.id)
        # schedule plate reads: biggest unconfirmed vehicles first, at most every 0.3 s per vehicle
        cands = sorted([tr for tr in visible if not tr.confirmed and not tr.pending and t - tr.last_read_t >= 0.3
                        and (tr.box[2] - tr.box[0]) >= self.MIN_READ_W], key=lambda tr: -(tr.box[2] - tr.box[0]) * (tr.box[3] - tr.box[1]))
        if self.mode == 'analysis':
            for tr in cands[:self.reads_per_frame]:
                tr.last_read_t = t
                self._apply_read(tr, *self._read(self._crop(frame, tr.box)))
        else:
            for tr in cands:
                if self.jobs.full():
                    break
                tr.last_read_t, tr.pending = t, True
                self.jobs.put((tr.id, self._crop(frame, tr.box)))
        for tr in visible:
            if tr.confirmed and not tr.announced:
                tr.announced = True
                events.append(self._event(tr, 'plate'))
        while self.tracker.finished:                      # vehicles that left the scene (ignore brief flickers)
            tr = self.tracker.finished.pop(0)
            if tr.hits >= self.MIN_LOG_HITS:
                events.append(self._event(tr, 'exit'))
        t_end = time.perf_counter()
        self.frames += 1
        self.proc_times.append(t_end - t0)
        return {
            'type': 'result', 't': t, 'frame': self.frames,
            'size': [frame.shape[1], frame.shape[0]],
            'tracks': [self._track_json(tr) for tr in visible],
            'events': events,
            'stats': {'vehicles': len(self.counted), 'on_screen': len(visible),
                      'fps': round(len(self.proc_times) / max(sum(self.proc_times), 1e-6), 1),
                      'calibrated': self.speed.H is not None, 'queue': self.jobs.qsize()},
            'timings_ms': {'detection': round(1000 * (t_det - t0), 1), 'total': round(1000 * (t_end - t0), 1)},
        }

    @staticmethod
    def _track_json(tr):
        return {'id': tr.id, 'hits': tr.hits, 'box': [round(float(v), 1) for v in tr.box], 'score': round(tr.score, 3),
                'plate': tr.plate, 'plate_conf': round(tr.plate_conf, 3), 'confirmed': tr.confirmed,
                'speed': None if tr.speed is None else round(tr.speed, 1), 'approx': tr.speed_approx,
                'median_speed': None if tr.median_speed is None else round(tr.median_speed, 1),
                'max_speed': None if tr.max_speed is None else round(tr.max_speed, 1),
                'violation': tr.violation, 'trail': [[round(p[1], 1), round(p[2], 1)] for p in list(tr.path)[-20:]]}

    def _event(self, tr, kind):
        avg = float(np.mean(tr.speeds)) if tr.speeds else None
        return {'kind': kind, 'id': tr.id, 'plate': tr.plate, 'plate_conf': round(tr.plate_conf, 3),
                'confirmed': tr.confirmed, 'speed': None if tr.speed is None else round(tr.speed, 1),
                'max_speed': None if tr.max_speed is None else round(tr.max_speed, 1),
                'avg_speed': None if avg is None else round(avg, 1), 'approx': tr.speed_approx,
                'median_speed': None if tr.median_speed is None else round(tr.median_speed, 1),
                'violation': tr.violation, 'violation_speed': None if tr.violation_speed is None else round(tr.violation_speed, 1),
                't_first': round(tr.t_first, 2), 't_last': round(tr.t_last, 2),
                'snapshot': tr.snapshot, 'plate_img': tr.plate_img}
