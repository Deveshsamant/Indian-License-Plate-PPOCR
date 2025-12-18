<div align="center">

# 🚗 Car License Plate Detection & Recognition Assignment

### Using PaddleOCR (PPOCR) v5 & v4

![Python](https://img.shields.io/badge/Python-3.7+-blue.svg)
![PaddleOCR](https://img.shields.io/badge/PaddleOCR-3.0-orange.svg)
![Colab](https://img.shields.io/badge/Google-Colab-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**Create functional training and inference pipelines for license plate recognition**

[📚 Documentation](#-reference-resource) • [📋 Requirements](#-requirements) • [✅ Evaluation](#-evaluation-criteria)

---

</div>

## 📋 Assignment Overview

Create **two comprehensive Google Colab notebooks** for training and inference on car license plate detection and recognition using **PaddleOCR (PPOCR) v5** and **PPOCR v4** models.

> ⚠️ **Important**: You are free to use AI tools (ChatGPT, Claude, etc.) for assistance, but the final notebooks must be **fully functional and executable end-to-end**.

---

## 🎯 Deliverables

### 📓 Notebook 1: Training Pipeline

**File**: `PPOCR_License_Plate_Training.ipynb`

| Section | Description |
|---------|-------------|
| 🔧 **Setup** | Install PaddleOCR and dependencies |
| 📊 **Dataset** | Prepare your own dataset (min. 100 images) |
| 📥 **Models** | Download pre-trained PP-OCRv5 & PP-OCRv4 models |
| 🚀 **Training** | Train both PPOCR v5 and v4 models |
| 📈 **Visualization** | Display loss curves, accuracy metrics |
| ✅ **Evaluation** | Evaluate models on validation set |
| 💾 **Export** | Export models to inference format |
| 📊 **Comparison** | Compare results and summarize findings |

#### Key Components:
- ✅ Setup and installation
- ✅ **Dataset preparation** (you must gather your own dataset with minimum **100 images**)
- ✅ Pre-trained model download (PP-OCRv5_server_rec and PP-OCRv4_server_rec)
- ✅ Training pipeline for both PPOCR v5 and v4 models
- ✅ Training progress visualization (loss curves, accuracy metrics)
- ✅ Model evaluation on validation set
- ✅ Model export to inference format
- ✅ Results comparison and summary

---

### 🔍 Notebook 2: Inference Pipeline

**File**: `PPOCR_License_Plate_Inference.ipynb`

| Section | Description |
|---------|-------------|
| 🔧 **Setup** | Load trained models |
| 🖼️ **Images** | Prepare test images |
| 🔮 **Inference** | Run inference with both models |
| 🎨 **Annotations** | Visualize results with bounding boxes |
| 📊 **Comparison** | Side-by-side model comparison |
| 📦 **Batch** | Process multiple images |
| 🔍 **Analysis** | Error analysis and insights |

#### Key Components:
- ✅ Setup and model loading (PPOCR v5 and v4)
- ✅ Test image preparation
- ✅ Inference on test images with both models
- ✅ **Annotated results** showing:
  - 🖼️ Original images
  - 📦 Bounding boxes and recognized text
  - 📊 Confidence scores
- ✅ Side-by-side comparison of PPOCR v5 vs v4 results
- ✅ Batch processing with summary statistics
- ✅ Error analysis
- ✅ Results visualization and export

---

## 📌 Requirements

### 📸 Dataset Requirements

| Requirement | Details |
|------------|---------|
| **Minimum Size** | 🎯 **100 images** of car license plates |
| **Collection** | You must collect your own dataset |
| **Format** | PPOCR text recognition format (`image_path\tlabel`) |
| **Split** | 80% training, 20% validation |
| **Documentation** | Document data collection source and methodology |

### 🤖 Models to Use

| Model | Version | Options |
|-------|---------|---------|
| **PPOCR v5** | Latest | `PP-OCRv5_server_rec` or `PP-OCRv5_mobile_rec` |
| **PPOCR v4** | Previous | `PP-OCRv4_server_rec` or `PP-OCRv4_mobile_rec` |

### ✨ Key Features to Demonstrate

- ✅ Complete functional training pipeline
- ✅ Complete functional inference pipeline
- ✅ Visual annotations on images (bounding boxes, text labels, confidence scores)
- ✅ Model comparison and analysis
- ✅ All results clearly displayed and documented

---

## 📚 Reference Resource

<div align="center">

### 🌐 [PaddleOCR Official Documentation](https://www.paddleocr.ai/main/en/index.html)

All information regarding installation, training, inference, and API usage can be found in the official PaddleOCR documentation.

[🔗 Visit Documentation →](https://www.paddleocr.ai/main/en/index.html)

</div>

---

## ✅ Evaluation Criteria

| Criteria | Weight | Description |
|----------|--------|-------------|
| 🎯 **Functionality** | **50%** | Both notebooks must run successfully from start to finish |
| 📋 **Completeness** | **30%** | All required sections and features are present |
| 🎨 **Visualization** | **15%** | Clear annotations, results display, and comparisons |
| 📝 **Documentation** | **5%** | Well-organized with clear explanations |

---

## 📤 Submission Guidelines

### Required Files

1. **Two Colab Notebooks**:
   - 📓 `PPOCR_License_Plate_Training.ipynb`
   - 🔍 `PPOCR_License_Plate_Inference.ipynb`

### Submission Checklist

- [ ] Notebooks are fully executable (run top to bottom without errors)
- [ ] Well-documented with markdown cells
- [ ] Include all outputs and visualizations
- [ ] Dataset meets minimum requirement (100+ images)
- [ ] Both PPOCR v5 and v4 models are implemented

### How to Submit

Share your notebooks via:
- 🔗 **Google Colab** (shareable link)
- 📦 **GitHub Repository** (with proper README)

---

## 💡 Important Notes

> 💬 **AI Tools Allowed**: Feel free to use ChatGPT, Claude, or any AI assistance tools

> ⚡ **Focus on Functionality**: The most important aspect is that your notebooks work end-to-end

> 📖 **Reference Documentation**: Use the official PaddleOCR website to understand PPOCR implementation

> 📊 **Minimum Dataset**: 100 images is the minimum requirement; more is better

> ❓ **Questions**: Reach out if you need clarification

---

<div align="center">

## 🚀 Good Luck!

**Happy Coding!** 🎉

---

Made with ❤️ for Internship Candidates

</div>
