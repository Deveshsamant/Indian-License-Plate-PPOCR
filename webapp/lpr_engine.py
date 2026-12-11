"""Fast Indian licence-plate reader: PP-OCRv5 mobile text detector + our fine-tuned PP-OCRv5 / PP-OCRv4 recogniser,
all exported to ONNX and run with ONNX Runtime (no PaddlePaddle needed at serving time).

Pipeline (same as the inference notebook):
  photo -> text detection (DB) -> perspective-crop every text box -> CTC recognition (batched)
        -> pick the plate: Indian plate grammar first, then confidence; two stacked boxes are merged for two-line plates.
"""
from __future__ import annotations

import math
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
import yaml

# Indian registration marks: <state/UT code><district 1-2 digits><series 0-3 letters><number 1-4 digits>, or Bharat series
STATE_CODES = ('AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL OD OR PB PY RJ SK TN TR TS '
               'UA UK UP WB').split()
PLATE_RE = re.compile(r'^((?:' + '|'.join(STATE_CODES) + r')\d{1,2}[A-Z]{0,3}\d{1,4}|\d{2}BH\d{4}[A-Z]{1,2})$')


def normalize_plate(text: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', str(text).upper())


def _session(path: str, force_cpu: bool = False) -> ort.InferenceSession:
    """GPU when available (CUDA, or DirectML = any DirectX-12 GPU on Windows), otherwise CPU.
    Set LPR_DEVICE=cpu to force the CPU."""
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = max(1, (os.cpu_count() or 4))
    so.log_severity_level = 3
    wanted = ['CPUExecutionProvider'] if force_cpu or os.environ.get('LPR_DEVICE', '').lower() == 'cpu' else \
        ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
    providers = [p for p in wanted if p in ort.get_available_providers()]
    dml_dev = os.environ.get('LPR_DML_DEVICE')            # DirectML adapter index (laptops: 0/1 = iGPU or dGPU)
    if dml_dev is not None and 'DmlExecutionProvider' in providers:
        providers = [('DmlExecutionProvider', {'device_id': int(dml_dev)}) if p == 'DmlExecutionProvider' else p
                     for p in providers]
    if any('Dml' in str(p) for p in providers):  # DirectML requirements
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(path, so, providers=providers)


class _SystemGpuMutex:
    """Windows named mutex shared by every copy of this app (web server, process_video.py, ...): two processes that
    submit DirectML work at the same time slow each other down ~10x, taking turns per model call keeps both usable."""

    def __init__(self, name='Local\\LPR_DirectML_GPU'):
        self.h = None
        if os.name == 'nt':
            import ctypes
            k = ctypes.WinDLL('kernel32', use_last_error=True)
            k.CreateMutexW.restype = ctypes.c_void_p
            k.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
            k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k.ReleaseMutex.argtypes = [ctypes.c_void_p]
            self.k, self.h = k, k.CreateMutexW(None, False, name)

    def acquire(self):
        if self.h:
            self.k.WaitForSingleObject(self.h, 0xFFFFFFFF)   # INFINITE (an abandoned mutex is also granted)

    def release(self):
        if self.h:
            self.k.ReleaseMutex(self.h)


class _GpuGate:
    """One model call on the GPU at a time (DirectML can deadlock when several threads submit work at once).
    Priority callers (the per-frame vehicle detector) go before waiting background work (plate reading),
    so a frame never queues behind more than the one call already running."""

    def __init__(self):
        self._cv = threading.Condition()
        self._busy = False
        self._priority_waiting = 0
        self._system = _SystemGpuMutex()

    @contextmanager
    def hold(self, priority: bool = False):
        with self._cv:
            if priority:
                self._priority_waiting += 1
            while self._busy or (not priority and self._priority_waiting):
                self._cv.wait()
            if priority:
                self._priority_waiting -= 1
            self._busy = True
        self._system.acquire()                         # same thread acquires and releases (Windows mutex rule)
        try:
            yield
        finally:
            self._system.release()
            with self._cv:
                self._busy = False
                self._cv.notify_all()


_GPU = _GpuGate()


def _run(model, x, priority: bool = False):
    """Run a session (x = array for the single input, or a feed dict); if the GPU backend fails
    (e.g. a driver timeout), rebuild that model on the CPU and retry once."""
    feed = x if isinstance(x, dict) else {model.inp: x}
    try:
        if model.sess.get_providers()[0] == 'CPUExecutionProvider':
            return model.sess.run(None, feed)
        with _GPU.hold(priority):
            return model.sess.run(None, feed)
    except Exception as e:
        if model.sess.get_providers()[0] == 'CPUExecutionProvider':
            raise
        print(f'[lpr] GPU inference failed ({str(e)[:80]}...) - switching {os.path.basename(model.onnx_path)} to CPU')
        model.sess = _session(model.onnx_path, force_cpu=True)
        return model.sess.run(None, feed)


def active_device(sess: ort.InferenceSession) -> str:
    p = sess.get_providers()[0]
    return {'CUDAExecutionProvider': 'GPU (CUDA)', 'DmlExecutionProvider': 'GPU (DirectML)'}.get(p, 'CPU')


# ----------------------------------------------------------------------------------------------- detection
class TextDetector:
    def __init__(self, onnx_path: str, resize_long: int = 960, thresh=0.3, box_thresh=0.6, unclip_ratio=1.5):
        self.sess = _session(onnx_path)
        self.onnx_path = onnx_path
        self.inp = self.sess.get_inputs()[0].name
        self.resize_long, self.thresh, self.box_thresh, self.unclip_ratio = resize_long, thresh, box_thresh, unclip_ratio
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def _preprocess(self, img):
        h, w = img.shape[:2]
        ratio = self.resize_long / max(h, w) if max(h, w) > self.resize_long else 1.0
        nh = max(32, int(round(h * ratio / 32)) * 32)
        nw = max(32, int(round(w * ratio / 32)) * 32)
        x = cv2.resize(img, (nw, nh)).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        return x.transpose(2, 0, 1)[None], (h / nh, w / nw)

    def _unclip(self, box):
        poly = np.array(box)
        area = cv2.contourArea(poly.astype(np.float32))
        length = cv2.arcLength(poly.astype(np.float32), True)
        if length == 0:
            return None
        offset = pyclipper.PyclipperOffset()
        offset.AddPath([tuple(p) for p in poly.astype(np.int64)], pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        out = offset.Execute(area * self.unclip_ratio / length)
        return np.array(out[0]) if out else None

    @staticmethod
    def _box_score(pred, box):
        h, w = pred.shape
        xs, ys = box[:, 0], box[:, 1]
        x0, x1 = int(np.clip(np.floor(xs.min()), 0, w - 1)), int(np.clip(np.ceil(xs.max()), 0, w - 1))
        y0, y1 = int(np.clip(np.floor(ys.min()), 0, h - 1)), int(np.clip(np.ceil(ys.max()), 0, h - 1))
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        cv2.fillPoly(mask, [(box - [x0, y0]).astype(np.int32)], 1)
        return float(cv2.mean(pred[y0:y1 + 1, x0:x1 + 1], mask)[0])

    def __call__(self, img):
        x, (ry, rx) = self._preprocess(img)
        pred = _run(self, x)[0][0, 0]
        bitmap = (pred > self.thresh).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes, scores = [], []
        for c in contours[:1000]:
            rect = cv2.minAreaRect(c)
            if min(rect[1]) < 3:
                continue
            box = cv2.boxPoints(rect)
            score = self._box_score(pred, box)
            if score < self.box_thresh:
                continue
            exp = self._unclip(box)
            if exp is None:
                continue
            rect = cv2.minAreaRect(exp.reshape(-1, 1, 2).astype(np.float32))
            if min(rect[1]) < 5:
                continue
            box = cv2.boxPoints(rect) * [rx, ry]
            box[:, 0] = np.clip(box[:, 0], 0, img.shape[1] - 1)
            box[:, 1] = np.clip(box[:, 1], 0, img.shape[0] - 1)
            boxes.append(order_quad(box)); scores.append(score)
        return boxes, scores


# ----------------------------------------------------------------------------------------------- recognition
class TextRecognizer:
    def __init__(self, onnx_path: str, yml_path: str):
        self.sess = _session(onnx_path)
        self.inp = self.sess.get_inputs()[0].name
        cfg = yaml.safe_load(open(yml_path, encoding='utf-8'))
        chars = list(cfg['PostProcess']['character_dict'])
        self.chars = ['blank'] + chars + [' ']          # same convention as PaddleOCR CTCLabelDecode(use_space_char=True)
        self.onnx_path = onnx_path
        self.batch = 8

    def __call__(self, crops, batch_size=None):
        batch_size = batch_size or self.batch
        if not crops:
            return [], []
        order = np.argsort([c.shape[1] / max(c.shape[0], 1) for c in crops])
        texts, scores = [None] * len(crops), [0.0] * len(crops)
        for s in range(0, len(crops), batch_size):
            idx = order[s:s + batch_size]
            max_ratio = max(320 / 48, *[crops[i].shape[1] / max(crops[i].shape[0], 1) for i in idx])
            W = int(48 * max_ratio)
            W = int(math.ceil(W / 160) * 160)          # width buckets 320/480/640/... -> few distinct shapes
            batch = np.zeros((len(idx), 3, 48, W), np.float32)
            for k, i in enumerate(idx):
                h, w = crops[i].shape[:2]
                rw = min(W, int(math.ceil(48 * w / max(h, 1))))
                x = cv2.resize(crops[i], (rw, 48)).astype(np.float32) / 255.0
                batch[k, :, :, :rw] = ((x - 0.5) / 0.5).transpose(2, 0, 1)
            probs = _run(self, batch)[0]
            ids, conf = probs.argmax(-1), probs.max(-1)
            for k, i in enumerate(idx):
                chars, cs, prev = [], [], -1
                for t, c in enumerate(ids[k]):
                    if c != 0 and c != prev:
                        chars.append(self.chars[c]); cs.append(conf[k, t])
                    prev = c
                texts[i] = ''.join(chars)
                scores[i] = float(np.mean(cs)) if cs else 0.0
        return texts, scores


# ----------------------------------------------------------------------------------------------- geometry helpers
def order_quad(pts):
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def warp_crop(img, quad, pad=0.08):
    q = order_quad(quad)
    w = int(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
    w, h = max(w, 4), max(h, 4)
    c = q.mean(0)
    q = c + (q - c) * np.array([1 + pad, 1 + 2.5 * pad], np.float32)
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def rect_of(quads):
    p = np.concatenate([np.asarray(q).reshape(-1, 2) for q in quads])
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def select_plate(quads, texts, scores):
    rects = [rect_of([q]) for q in quads]
    cands = [dict(text=normalize_plate(t), score=s, members=[i]) for i, (t, s) in enumerate(zip(texts, scores))]
    for i, a in enumerate(rects):                      # two-line plates: box j directly below box i
        for j, b in enumerate(rects):
            if i == j:
                continue
            ha, hb = a[3] - a[1], b[3] - b[1]
            overlap = min(a[2], b[2]) - max(a[0], b[0])
            if (b[1] > a[1] + 0.5 * ha and b[1] - a[3] < 0.8 * ha and overlap > 0.5 * min(a[2] - a[0], b[2] - b[0])
                    and 0.5 < hb / max(ha, 1e-6) < 2.0):
                cands.append(dict(text=normalize_plate(texts[i]) + normalize_plate(texts[j]),
                                  score=(scores[i] + scores[j]) / 2, members=[i, j]))
    cands = [c for c in cands if len(c['text']) >= 4]
    if not cands:
        return None
    for c in cands:
        c['valid'] = bool(PLATE_RE.match(c['text']))
        c['box'] = rect_of([quads[k] for k in c['members']])
    return max(cands, key=lambda c: (c['valid'], c['score'] if c['valid'] else c['score'] * min(len(c['text']), 10) / 10))


# ----------------------------------------------------------------------------------------------- full reader
@dataclass
class PlateResult:
    plate: str | None
    confidence: float
    valid_format: bool
    box: list | None
    texts: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)


class PlateReader:
    def __init__(self, model_dir: str, recognizer: str = 'PP-OCRv5'):
        self.model_dir = model_dir
        self.detector = TextDetector(os.path.join(model_dir, 'PP-OCRv5_mobile_det.onnx'))
        self.recognizers = {}
        for tag in ('PP-OCRv5', 'PP-OCRv4'):
            onnx_path = os.path.join(model_dir, f'{tag}_server_rec_plate.onnx')
            if os.path.exists(onnx_path):
                self.recognizers[tag] = TextRecognizer(onnx_path, os.path.join(model_dir, f'{tag}_server_rec_plate.yml'))
        if not self.recognizers:
            raise FileNotFoundError(f'No recogniser ONNX files in {model_dir} - run download_models.py first')
        self.default = recognizer if recognizer in self.recognizers else next(iter(self.recognizers))
        # warm-up so the first real request is fast
        dummy = np.full((480, 640, 3), 127, np.uint8)
        self.read(dummy)
        for rec in self.recognizers.values():               # pre-build the common recogniser shapes
            for w in (320, 480, 640, 960):
                rec([np.full((48, w, 3), 127, np.uint8)])

    def read(self, img, recognizer: str | None = None) -> PlateResult:
        rec = self.recognizers[recognizer or self.default]
        t0 = time.perf_counter()
        quads, det_scores = self.detector(img)
        t1 = time.perf_counter()
        crops = [warp_crop(img, q) for q in quads]
        texts, scores = rec(crops)
        t2 = time.perf_counter()
        plate = select_plate(quads, texts, scores)
        timings = dict(detection=round(1000 * (t1 - t0), 1), recognition=round(1000 * (t2 - t1), 1),
                       total=round(1000 * (time.perf_counter() - t0), 1))
        boxes = [dict(quad=q.round(1).tolist(), text=t, score=round(s, 4)) for q, t, s in zip(quads, texts, scores)]
        if not plate:
            return PlateResult(None, 0.0, False, None, boxes, timings)
        return PlateResult(plate['text'], round(plate['score'], 4), plate['valid'], [round(v, 1) for v in plate['box']],
                           boxes, timings)
