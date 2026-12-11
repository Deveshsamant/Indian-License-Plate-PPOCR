"""Train a YOLO11 VEHICLE detector on the Indian Driving Dataset (IDD) on a Kaggle GPU (T4 x2).

Data: redzapdos123/indian-driving-dataset-detections-yolov11 (IDD-Detection in YOLO format, CC BY-NC-SA 4.0,
original dataset by IIIT Hyderabad). Indian roads: autorickshaws, two-wheelers, buses, trucks, mixed traffic.

The 15 IDD classes are reduced to the 7 vehicle types the traffic monitor reports:
  car | autorickshaw | bus | truck (+ caravan, trailer) | motorcycle | bicycle | other_vehicle (IDD 'vehicle fallback')
Output in /kaggle/working: vehicle_det.onnx (640x640, raw YOLO head; NMS in the app), best.pt, metrics.json, curves.
"""
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import time

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics>=8.3,<9', 'onnx', 'onnxslim'], check=True)

import torch                                 # noqa: E402
from ultralytics import YOLO                 # noqa: E402

IN, OUT = '/kaggle/input', '/kaggle/working'
DS = os.path.join(OUT, 'idd_vehicles')
NAMES = ['car', 'autorickshaw', 'bus', 'truck', 'motorcycle', 'bicycle', 'other_vehicle']
IDD_TO_OURS = {4: 0, 1: 1, 3: 2, 13: 3, 5: 3, 11: 3, 6: 4, 2: 5, 14: 6}   # IDD ids -> ours (others dropped)
MAX_IMAGES = {'train': 26000, 'val': 2500, 'test': 2500}
HOURS = 6.5                                  # training time budget (Kaggle sessions stop at 12 h)

t_start = time.time()
print('GPUs:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
roots = glob.glob(os.path.join(IN, '**', 'IDDDetectionsYOLODataset'), recursive=True)
assert roots, 'IDD dataset not attached'
root = roots[0]
print('IDD root:', root)

counts = {}
for split, n_max in MAX_IMAGES.items():
    imgs = sorted(glob.glob(os.path.join(root, split, 'images', '*')))
    random.Random(0).shuffle(imgs)
    imgs = imgs[:n_max]
    os.makedirs(os.path.join(DS, split, 'images'), exist_ok=True)
    os.makedirs(os.path.join(DS, split, 'labels'), exist_ok=True)
    per_class = [0] * len(NAMES)
    for img in imgs:
        stem = os.path.splitext(os.path.basename(img))[0]
        lab = os.path.join(root, split, 'labels', stem + '.txt')
        lines = []
        if os.path.exists(lab):
            for ln in open(lab):
                p = ln.split()
                if len(p) >= 5 and int(float(p[0])) in IDD_TO_OURS:
                    c = IDD_TO_OURS[int(float(p[0]))]
                    lines.append(f'{c} ' + ' '.join(p[1:5])); per_class[c] += 1
        os.symlink(img, os.path.join(DS, split, 'images', os.path.basename(img)))
        with open(os.path.join(DS, split, 'labels', stem + '.txt'), 'w') as f:
            f.write('\n'.join(lines) + ('\n' if lines else ''))
    counts[split] = {'images': len(imgs), 'boxes': dict(zip(NAMES, per_class))}
    print(split, counts[split], flush=True)

data_yaml = os.path.join(DS, 'data.yaml')
with open(data_yaml, 'w') as f:
    f.write(f'path: {DS}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n'
            + ''.join(f'  {i}: {n}\n' for i, n in enumerate(NAMES)))

ngpu = torch.cuda.device_count()
device = ','.join(str(i) for i in range(ngpu)) if ngpu > 1 else 0
model = YOLO('yolo11s.pt')                    # COCO-pretrained (already knows car/bus/truck/motorcycle/bicycle)
model.train(data=data_yaml, imgsz=640, epochs=40, patience=12, batch=32, device=device, workers=4,
            project=os.path.join(OUT, 'runs'), name='vehicle', exist_ok=True, seed=0, cos_lr=True,
            close_mosaic=5, plots=True, time=HOURS)

best_pt = os.path.join(OUT, 'runs', 'vehicle', 'weights', 'best.pt')
best = YOLO(best_pt)
res = {}
for split in ('val', 'test'):
    m = best.val(data=data_yaml, imgsz=640, device=0, split=split, plots=True,
                 project=os.path.join(OUT, 'runs'), name=f'vehicle_{split}', exist_ok=True)
    res[split] = {'mAP50': float(m.box.map50), 'mAP50_95': float(m.box.map), 'precision': float(m.box.mp),
                  'recall': float(m.box.mr),
                  'per_class_mAP50_95': {NAMES[c]: float(v) for c, v in zip(m.box.ap_class_index, m.box.maps[m.box.ap_class_index])}}
metrics = {'eval': res, 'data': counts, 'minutes': round((time.time() - t_start) / 60, 1)}
print(json.dumps(metrics, indent=1))
json.dump(metrics, open(os.path.join(OUT, 'metrics.json'), 'w'), indent=1)
onnx_path = best.export(format='onnx', imgsz=640, opset=17, simplify=True, dynamic=False)
shutil.copy(onnx_path, os.path.join(OUT, 'vehicle_det.onnx'))
shutil.copy(best_pt, os.path.join(OUT, 'vehicle_det_best.pt'))
for f in ('results.png', 'results.csv', 'BoxPR_curve.png', 'confusion_matrix_normalized.png', 'val_batch0_pred.jpg'):
    p = os.path.join(OUT, 'runs', 'vehicle', f)
    if os.path.exists(p):
        shutil.copy(p, os.path.join(OUT, 'vehicle_' + f))
shutil.rmtree(DS, ignore_errors=True)
print('done in', round((time.time() - t_start) / 60, 1), 'min')
