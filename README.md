<div align="center">

# 🚗 Indian License Plate Recognition with PaddleOCR: PP-OCRv5 vs PP-OCRv4

**Fine-tuning, evaluating and comparing PaddleOCR text recognisers on real Indian vehicle photos**

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PaddlePaddle](https://img.shields.io/badge/PaddlePaddle--GPU-3.3.1-blue.svg)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-3.8.0-orange.svg)
![Colab](https://img.shields.io/badge/Google-Colab%20T4-yellow.svg)

| Notebook | Open |
|---|---|
| 📓 **Training**: `PPOCR_License_Plate_Training.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deveshsamant/Indian-License-Plate-PPOCR/blob/main/PPOCR_License_Plate_Training.ipynb) |
| 🔍 **Inference**: `PPOCR_License_Plate_Inference.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Deveshsamant/Indian-License-Plate-PPOCR/blob/main/PPOCR_License_Plate_Inference.ipynb) |

</div>

---

## 📋 What this project does

1. **Builds a license-plate recognition dataset** from ~1.7k real Indian vehicle photos with human-typed plate numbers.
2. **Fine-tunes two PaddleOCR recognisers** with identical settings: `PP-OCRv5_server_rec` and `PP-OCRv4_server_rec`.
3. **Measures everything**: zero-shot baseline vs fine-tuned, loss/accuracy curves, official `tools/eval.py` metrics,
   character error rate, speed and model size.
4. **Exports** both models to inference format.
5. **Runs a full detection + recognition pipeline** on whole vehicle images (`PP-OCRv5_server_det` → plate selection →
   fine-tuned recogniser). It draws **bounding boxes, recognised text and confidence scores**, compares v5 and v4 side by side,
   processes the whole test set in batch, and performs **error analysis**.

The original assignment brief is in [`Intern_Assignment_PPOCR_License_Plate.md`](Intern_Assignment_PPOCR_License_Plate.md).

## 🗂️ Repository structure

```
├── PPOCR_License_Plate_Training.ipynb    # Notebook 1: dataset → baseline → training → curves → eval → export → comparison
├── PPOCR_License_Plate_Inference.ipynb   # Notebook 2: load models → detect + recognise → annotate → compare → batch → errors
├── DATASET.md                            # data source, cleaning rules, split methodology, statistics
├── Intern_Assignment_PPOCR_License_Plate.md
└── README.md
```

## 📊 Dataset (summary; full details in [DATASET.md](DATASET.md))

| | |
|---|---|
| Source | Kaggle: [Indian vehicle license plate dataset](https://www.kaggle.com/datasets/saisirishan/indian-vehicle-dataset) (CC BY-NC-ND 4.0, used for non-commercial academic work) |
| Content | Real photos of Indian vehicles (mostly cars) from OLX listings, Google Images and road video frames |
| Labels | Pascal-VOC XML per image: plate bounding box + plate number (human-annotated) |
| After cleaning | **1,691 plates** (6 dropped: 1 missing image, 2 non-plate labels such as `blur`, 3 implausible lengths) |
| Split | **80 / 20 = 1,353 train / 338 val**, grouped **by plate number** so video frames of the same vehicle never appear in both splits |
| Format | PaddleOCR recognition format: `crops/00042.jpg<TAB>MH20EE7601` |

## 🧠 Method

| Step | Detail |
|---|---|
| Pre-processing | upper-case + keep `A–Z0–9`; crop the plate box with a 6 % / 15 % margin |
| Models | `PP-OCRv5_server_rec` (PP-HGNetV2-B4) and `PP-OCRv4_server_rec` (PP-HGNet-small), both SVTR-HGNet with a CTC head + NRTR guidance head |
| Initialisation | official PaddleOCR pre-trained checkpoints, original character dictionaries (heads load unchanged) |
| Training | 25 epochs, batch 64, Adam, cosine LR 2e-4 with 2 warm-up epochs, multi-scale sampler (heights 32/48/64), each config's default augmentations (`RecAug`; v4 also `RecConAug`), best checkpoint chosen by validation accuracy |
| Evaluation | official `tools/eval.py` (exact-match acc, normalised edit distance) + our own plate accuracy / CER / latency via the `paddleocr` API |
| Inference | `PP-OCRv5_server_det` finds text regions → perspective crop → recogniser → **plate selection**: Indian plate regex + confidence, with merging of two-line plates |

## 🏁 Results

The notebooks print and plot every number. Running the training notebook writes `results/summary.json`, and the
inference notebook writes `inference_results/summary_metrics.csv`. Copy the headline numbers from those files into this table:

| Model | Zero-shot plate acc | Fine-tuned plate acc | Fine-tuned CER | End-to-end acc (full image) | ms / plate |
|---|---|---|---|---|---|
| PP-OCRv5_server_rec | *see notebook* | *see notebook* | *see notebook* | *see notebook* | *see notebook* |
| PP-OCRv4_server_rec | *see notebook* | *see notebook* | *see notebook* | *see notebook* | *see notebook* |

## ▶️ How to run

1. Open the **training notebook** in Colab → `Runtime → Change runtime type → T4 GPU` → `Runtime → Run all`.
   * It downloads the dataset (public Kaggle dataset, so no API key is needed) and the pre-trained weights, trains both models
     (about 75–90 min in total on a free T4), evaluates them, exports them, and saves `lp_ppocr_bundle.zip` to **Google Drive →
     `MyDrive/lp_ppocr/`** (you will be asked to authorise Drive once, in the last cell).
2. Open the **inference notebook** → T4 GPU → `Run all`. It loads the bundle from Drive automatically (about 10 min).
   * To test on your own photos, put them in `/content/lp_project/my_images/` or set `UPLOAD = True` in the custom-images cell.
   * If you don't run the training notebook first, the inference notebook still runs end-to-end with the official
     (not fine-tuned) models and prints a warning.

**Pinned versions:** `paddlepaddle-gpu==3.3.1` (CUDA 12.6 wheel), `paddleocr==3.8.0`, PaddleOCR GitHub tag `v3.8.0`.

## 🔑 Design decisions

* **Group split by plate number.** About 40 % of the images are video frames, often several frames of the same car.
  A random split would leak near-duplicates into validation and give inflated scores.
* **Zero-shot baseline + official reference model.** This shows what fine-tuning actually adds instead of reporting one
  number in isolation.
* **Shared detector in the inference comparison.** Both recognisers get identical text boxes, so the v5 vs v4 difference
  comes only from recognition. Scoring on the ground-truth crop as well separates recognition errors from detection errors.
* **Indian plate grammar** (`^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}$` or Bharat series `\d{2}BH\d{4}[A-Z]{1,2}`) is used to pick
  the plate among all text in the image (dealer stickers, brand names, etc.).
* **Self-tested.** Both notebooks were executed top to bottom in a reduced CPU "smoke" mode (`LP_SMOKE=1`) before release.
  The full GPU run happens in Colab.

## 📚 References

* PaddleOCR documentation: <https://www.paddleocr.ai/main/en/index.html>
* PaddleOCR text recognition module & fine-tuning guide: <https://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html>
* Dataset: Sai Sirisha N. et al., *Indian vehicle license plate dataset*, Kaggle.
