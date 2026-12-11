# 🚦 Local Traffic Monitor & Number Plate Reader

A local web app built on the models from this repository's notebooks. Everything runs on your own machine
with **ONNX Runtime**, using the GPU when one is available (CUDA, or DirectML on any DirectX-12 GPU on Windows).

| Page | What it does |
|---|---|
| **Photo** (`/`) | Upload, drop or paste a car photo → the plate number, its box on the photo, a plate crop and the confidence |
| **Live & video** (`/live`) | A video file or webcam → **every vehicle detected and tracked**, **plates read**, **speed estimated**, **over-limit vehicles flagged**, vehicle log with snapshots and CSV export |
| `process_video.py` | The same traffic analysis offline for a whole video file → annotated MP4 + CSV/JSON report |

## ▶️ Start

```powershell
cd webapp
.\start.bat
```

`start.bat` creates `.venv`, installs `requirements.txt`, runs `download_models.py`, starts the server and opens
<http://127.0.0.1:8000>. Manual start: `.venv\Scripts\python app.py`.

**Models** (`webapp/models/`, about 210 MB, not stored in git) are downloaded automatically by `download_models.py` from
[release v1.0](https://github.com/Deveshsamant/Indian-License-Plate-PPOCR/releases/tag/v1.0) (`lpr_onnx_models.zip`, 183 MB):

| File | Role | Source |
|---|---|---|
| `PP-YOLOE-S_vehicle.onnx` | vehicle detector (single class "vehicle", trained on traffic footage) | PaddleX official model, converted to ONNX |
| `PP-OCRv5_mobile_det.onnx` | text detector (finds the plate inside a vehicle / photo) | PaddleOCR official model, converted to ONNX |
| `PP-OCRv5_server_rec_plate.onnx` + `.yml` | **our fine-tuned** plate recogniser (default) | training notebook → [release v1.0](https://github.com/Deveshsamant/Indian-License-Plate-PPOCR/releases/tag/v1.0) → ONNX |
| `PP-OCRv4_server_rec_plate.onnx` + `.yml` | our fine-tuned PP-OCRv4 recogniser (switchable) | same |

The recognisers were exported with Paddle 3.3, which writes a fused `linear_v2` operator that `paddle2onnx` 2.1 cannot
convert. Each `linear_v2` was rewritten into the equivalent `matmul` + `add`. The ONNX models give **100% identical
text and confidence** to the Paddle originals on the test plates.

## 🧠 How the traffic mode works

```
frame ─► PP-YOLOE-S vehicle detector ─► ByteTrack-style tracker (stable IDs, motion prediction)
                                             │
             ┌───────────────────────────────┼─────────────────────────────────┐
             ▼                               ▼                                 ▼
   plate reading per vehicle        speed per vehicle                  event log
   crop → text det → fine-tuned     calibrated: 4 road points →         plate confirmed / over limit /
   recogniser, run in a background  homography → metres → robust        vehicle left, with snapshots
   worker; characters voted across  (Theil–Sen) velocity                → CSV export
   many frames + Indian plate       uncalibrated: pinhole estimate
   grammar (state codes)            from vehicle size (marked ≈)
```

* **Vehicles keep their number when hidden.** The tracker remembers a lost vehicle for up to 3 s and finds it again by
  appearance (colour layout) plus its predicted position; if a vehicle is lost for longer but shows the same confirmed
  plate again, it gets its old number back. On three Indian highway clips this cut duplicate vehicle IDs by 20–27%
  (44→32, 68→52, 90→72 vehicles logged) with the same plates read.
* **Timestamps are media time** (video time or capture time), so speeds stay correct even when processing is slower
  than real time.
* **Two modes:** *Real-time* plays the video normally and analyses frames as fast as the GPU allows, with plate reading in a
  background thread. *Accurate* steps through the video every 0.1 s and fully processes each step. Use Accurate for speed measurement.
* **Plate confirmation:** a plate counts as confirmed when its per-character vote matches the Indian format with a real state/UT code,
  has 7+ characters, and is supported by 2+ reads (or one read at ≥ 97% confidence).
* **Speed limits are enforced only with calibration.** Uncalibrated speeds are rough (assumed 65° field of view and
  typical vehicle width) and shown with "≈", so they never raise a violation.

### Calibrating speed (recommended)
Click **Calibrate speed**, then click 4 points on the road surface that form a real rectangle, in the order
near-left → near-right → far-right → far-left. Enter its width and length in metres. For example, one lane is about 3.5 m wide,
and the length can come from lane-marking spacing or any known distance. The calibration is saved in the browser.

## ✅ Verified results

| Test | Result |
|---|---|
| Synthetic clip with known truth (2 real car photos moving at 54.0 and 32.4 km/h, calibrated) | measured **53.6** and **32.4 km/h** (median), both plates read correctly (`MH12NJ5838`, `MH20CS9817`), the 50 km/h limit flagged only the faster car |
| Real street footage: Bengaluru, HSR Layout (free [Pexels clip](https://www.pexels.com/video/indian-city-bengaluru-hsr-layout-main-road-traffic-16177622/), 1080p, 10.7 s, dense mixed traffic) | dozens of cars, autos and bikes tracked; 4–5 plates confirmed per run (e.g. `KA01MW4498`, `HR51AZ3919`, `TN55CZ5446`); uncalibrated median speed ≈ 19–22 km/h |
| Photo mode on 60 held-out dataset photos | 82% of plates exactly right, end-to-end |

**Speed on this laptop** (GTX 1650 Ti via DirectML): photo mode ≈ 0.15 s per photo; vehicle detection ≈ 50–80 ms per frame;
traffic mode ≈ 5–8 processed frames/s in real-time mode on 1080p highway footage. CPU-only is roughly 10× slower. A faster GPU scales this up.
Vehicle detection has priority on the GPU over background plate reading, and plates are only attempted on vehicles at least 80 px wide.
Run only one copy of the app at a time: two processes sharing a DirectML GPU slow each other down a lot.

## Troubleshooting

* **Suddenly 10–50× slower** (the status shows "GPU running slowly"): the laptop is limiting the GPU's power because of heat.
  `nvidia-smi -q -d PERFORMANCE` then shows "SW Power Cap: Active" and "SW Thermal Slowdown: Active", with the GPU stuck at about 300 MHz.
  Use Windows power mode *Best performance* and your laptop maker's performance profile, keep the vents free, and let the machine cool.
  Speed comes back by itself.
* **Run one copy at a time.** The web app and `process_video.py` take turns on the GPU, but each gets roughly half the speed.

## Offline processing

```powershell
.venv\Scripts\python process_video.py traffic.mp4 --limit 50 --calib "100,620 1180,620 900,300 380,300" --calib-size 7 20
```

This writes `traffic_annotated.mp4`, `traffic_vehicles.csv` and `traffic_vehicles.json`. Run `--help` for all options.

## API

| Endpoint | |
|---|---|
| `POST /api/read` | multipart `image` (+ optional `model`) → plate, confidence, box, all text regions, timings |
| `WS /ws/traffic` | text = JSON config `{speed_limit, mode, model, calibration, fov_deg, reset}`; binary = 8-byte float64 timestamp + JPEG → per-frame tracks, events and stats |
| `GET /api/health` | device, models, traffic mode on/off |
| `GET /api/docs` | interactive OpenAPI docs |

Environment variables: `LPR_DEVICE=cpu` (force CPU), `LPR_DML_DEVICE=<n>` (choose the DirectML adapter), `LPR_PORT`, `LPR_HOST`, `LPR_MODEL_DIR`.
