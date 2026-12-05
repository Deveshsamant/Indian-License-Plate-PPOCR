# 📊 Dataset: Indian License Plates (recognition)

## 1. Source

| | |
|---|---|
| Dataset | **Indian vehicle license plate dataset** by Sai Sirisha N. and collaborators |
| Link | <https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset> |
| Licence | CC BY-NC-ND 4.0. Used unmodified for **non-commercial, academic** purposes; only derived crops are created at runtime, nothing is redistributed |
| Download | Public, so it downloads without a Kaggle API key: `https://www.kaggle.com/api/v1/datasets/download/saisirishan/indian-vehicle-dataset` (`kagglehub` fallback) |

### Why this dataset
The assignment asks for **car license plates** and a **text-recognition** label (`image_path<TAB>plate_text`).
Most public Indian plate datasets only contain bounding boxes (detection). This one also stores the **plate number,
typed by a human annotator**, in the `<name>` field of every Pascal-VOC XML. That gives real ground truth instead of
labels produced by another OCR model. It also contains **full vehicle images**, which the inference notebook needs to
demonstrate detection with bounding boxes.

### What it contains
| Folder | Origin | Images (after cleaning) |
|---|---|---|
| `State-wise_OLX/<STATE>/` | used-vehicle listings on OLX, organised by state | 601 |
| `google_images/` | Google Images search results | 436 |
| `video_images/` | frames from road videos (several frames per vehicle) | 654 |

## 2. Collection & preparation methodology

All steps are code in the training notebook (section 2) and are deterministic.

1. **Download & extract** the Kaggle archive (1,697 annotated images).
2. **Parse** every XML: image path, plate box `(xmin, ymin, xmax, ymax)`, raw plate text.
3. **Normalise** labels: upper-case, then keep only `A–Z` and `0–9` (removes spaces, dots and hyphens).
4. **Clean** (each drop is counted and printed):
   | rule | dropped |
   |---|---|
   | image file missing | 1 |
   | label is not a plate string (e.g. `blur`) | 2 |
   | implausible length (outside 6–11 characters) | 3 |
   | box narrower than 15 px or shorter than 6 px | 0 |
5. **Crop** each plate from the full image with a 6 % horizontal / 15 % vertical margin (PP-OCR recognisers are trained on
   text-line crops with a little background).
6. **Split 80/20, grouped by plate number** (seed 42). All images of the same plate number go to the same split. The
   `video_images` folder holds many frames of the same vehicle, so a random image-level split would put near-identical
   crops in both train and validation and inflate the scores. Groups are added to train until 80 % of images are reached.
7. **Write PaddleOCR recognition labels**: `rec_gt_train.txt` / `rec_gt_val.txt`, one `crops/00042.jpg\tMH20EE7601` line per crop,
   plus `dataset_manifest.json` (full-image path, box, label, source, split). The inference notebook uses the manifest to test
   on the *same* held-out vehicles.

## 3. Statistics (after cleaning)

| | |
|---|---|
| Plates (= images) | **1,691** |
| Train / Val | **1,353 (80.0 %) / 338 (20.0 %)** |
| Unique plate numbers | 978 (747 train / 231 val, **0 overlap**) |
| State / UT codes | 42 (MH 769, HR 81, TN 80, KL 78, DL 72, KA 47, GJ 46, AP 40, …) |
| Label length | 10 chars: 1,196 · 9: 413 · 8: 62 · 7: 10 · 11: 9 · 6: 1 |
| Matches the standard Indian format | 1,628 (96.3 %). The rest are old/temporary/non-standard plates, kept as labelled |
| Plate box width | median 124 px (10th percentile 62 px, 90th percentile 386 px) |
| Square-ish (likely two-line) plates | 162 (9.6 %) |

| split | OLX | Google | Video |
|---|---|---|---|
| train | 451 | 337 | 565 |
| val | 150 | 99 | 89 |

## 4. Known limitations
* **Label noise**: a small number of labels contain typos (e.g. `GJ1SCG7928` where the plate reads `GJ15CG7928`). They are
  kept, because changing labels would mean modifying the source annotations.
* **Maharashtra-heavy**: 45 % of plates start with `MH`. Rare state codes have only a handful of samples.
* **Two-line plates** are cropped as one image with both rows. The recogniser learns to read them top-then-bottom, but they
  remain the hardest layout.
