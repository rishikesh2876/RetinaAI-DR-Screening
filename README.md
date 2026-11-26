# RetinaAI: Agentic AI-Assisted Diabetic Retinopathy Screening and External Validation

## Project Overview
RetinaAI is an automated, multi-agent AI screening and diagnostic support framework for Diabetic Retinopathy (DR). The objective is to provide robust, reliable, and interpretable screening of retinal fundus photographs through coordinated specialized agents, combining Convolutional Neural Networks (CNNs) and Vision Transformers (ViTs) alongside explainable AI (Grad-CAM and attention map visualizations) and external dataset validation.

---

## Milestone Progress

- **Milestone 1 (Complete):** Project structure initialization, virtual environment (`venv`), and CUDA 12.6-enabled PyTorch (`2.14.1+cu126`) configuration with NVIDIA RTX 4050 Laptop GPU acceleration.
- **Milestone 2 (Complete):** Dataset validation (3,662 APTOS images), exploratory data analysis, two-stage stratified splitting (70% train / 15% validation / 15% internal test), deterministic conservative dark-border crop & Lanczos resize (224x224), and batch preprocessing with 100% success rate (3,662 / 3,662).
- **Milestone 3 (Complete):** Pretrained EfficientNet-B0 CNN architecture implementation, two-stage transfer learning (frozen feature extraction + full backbone fine-tuning), class-imbalance weighting, mixed precision training (AMP), multi-experiment evaluation (81.27% accuracy, 0.8729 QWK, 0.6492 Macro F1), and checkpoint persistence (`checkpoints/cnn/best_model.pth`).
- **Milestone 4 (Pending):** Vision Transformer (ViT / Swin) architecture development and training.

---

## Dataset Ground Truth (APTOS 2019)

- **Total Labelled Images:** 3,662 (100% verified PNG format, 0 corrupt)
- **Class Distribution:**
  - `0 - No DR`: 1,805 (49.29%)
  - `1 - Mild`: 370 (10.10%)
  - `2 - Moderate`: 999 (27.28%)
  - `3 - Severe`: 193 (5.27%)
  - `4 - Proliferative DR`: 295 (8.06%)
- **Data Splits (Seed 42, 0 Leakage):**
  - **Train:** 2,562 images (69.96%)
  - **Validation:** 550 images (15.02%)
  - **Internal Test:** 550 images (15.02%)

---

## Milestone 3 CNN Experimental Benchmark

Evaluated on the internal validation split ($N=550$):

| Experiment | Configuration | Val Loss | Accuracy | Macro F1 | QWK | Epochs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Exp 1: Baseline** | Frozen backbone, standard CE | 0.6636 | 76.55% | 0.5090 | 0.7677 | 6 |
| **Exp 2: Fine-Tuned** | 2-stage transfer learning, standard CE | **0.4933** | **81.27%** | **0.6492** | 0.8729 | 10 |
| **Exp 3: Class-Weighted** | 2-stage transfer learning, balanced CE | 0.8094 | 76.55% | 0.6077 | **0.8740** | 10 |
| **Exp 4: Raw Images** | Raw uncropped images directly resized | 0.8302 | 77.09% | 0.6319 | 0.8735 | 6 |

---

## Quick Reproduction Commands

From the project root using the virtual environment:

```powershell
# Verify GPU acceleration
.\venv\Scripts\python.exe scripts\check_gpu.py

# Run dataset validation & exploratory data analysis
.\venv\Scripts\python.exe scripts\eda.py

# Create stratified train/val/test splits
.\venv\Scripts\python.exe scripts\split_dataset.py

# Run batch preprocessing (crops & resizes to 224x224)
.\venv\Scripts\python.exe scripts\preprocess.py

# Train CNN models (Milestone 3)
.\venv\Scripts\python.exe scripts\train_cnn.py --experiment finetuned

# Evaluate best CNN checkpoint on validation set
.\venv\Scripts\python.exe scripts\evaluate.py

# Run automated tests
.\venv\Scripts\python.exe -m pytest tests\ -v
```

---

## Research Disclaimer
> [!IMPORTANT]
> **Educational and Research Use Only:** RetinaAI is a prototype designed solely for academic research, education, and algorithmic benchmarking. It is **not** an FDA-cleared or CE-marked medical device and must **not** be used as a replacement for professional ophthalmic diagnosis, clinical judgment, or medical decision-making by a qualified eye care professional.
