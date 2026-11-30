# RetinaAI: Screening & Validation Workflow

## End-to-End System Workflow

```
+-------------------------------------------------------------------------------------------------+
|                                1. DATASET VALIDATION & AUDIT                                    |
|  - Verify 3,662 records in train.csv and matching 3,662 images in data/raw/train_images/       |
|  - Check 1-to-1 mapping, corrupt images (0), and valid 5-class severity labels (0 to 4)        |
+-------------------------------------------------------------------------------------------------+
                                                |
                                                v
+-------------------------------------------------------------------------------------------------+
|                                 2. STRATIFIED DATASET SPLIT                                     |
|  - Two-stage stratified split (seed = 42): Train (70%), Validation (15%), Internal Test (15%)  |
|  - Stored in data/splits/ with zero data leakage (0 overlapping IDs)                            |
+-------------------------------------------------------------------------------------------------+
                                                |
                                                v
+-------------------------------------------------------------------------------------------------+
|                                   3. IMAGE PREPROCESSING                                        |
|  - Load safely & transpose EXIF orientation                                                     |
|  - Ensure 3-channel RGB color space                                                             |
|  - Apply conservative dark-border cropping (intensity threshold = 10, padding = 1%)             |
|  - High-fidelity Lanczos resize to 224 x 224 pixels                                             |
|  - Store in data/processed/{train, validation, test}/ with audit manifests                      |
+-------------------------------------------------------------------------------------------------+
                                                |
                                                v
+-------------------------------------------------------------------------------------------------+
|                              4. RAW VS PREPROCESSED EXPERIMENTS                                 |
|  - Shared splits (data/splits/) feed both Raw and Preprocessed pipelines                        |
|  - Evaluate impact of dark-border removal on Quadratic Weighted Kappa (QWK) & Macro-F1          |
+-------------------------------------------------------------------------------------------------+
                                                |
                                                v
+-------------------------------------------------------------------------------------------------+
|                                5. FOUR-AGENT SCREENING PIPELINE                                 |
|  - Agent 1 (Image Quality): Laplacian blur & exposure gate (PASS/BORDERLINE/REJECT/INVALID)    |
|  - Agent 2 (DR Classification): ViT-Tiny 5-class grading & softmax probabilities (Grades 0-4)   |
|  - Agent 3 (Confidence): Top-2 margin, confidence tier (HIGH/MODERATE/LOW) & human review flag  |
|  - Agent 4 (Screening Report): Consolidates all outputs into JSON & Markdown audit reports      |
+-------------------------------------------------------------------------------------------------+
```

---

## Testing & Verification Commands

```powershell
# Launch interactive Streamlit screening dashboard
.\venv\Scripts\streamlit.exe run app.py

# Run complete multi-agent & frontend test suite
.\venv\Scripts\python.exe -m pytest tests\ -v
```

---

## Dataset Organization

```text
data/
├── raw/
│   ├── train.csv                      # 3,662 labelled retinal fundus metadata records
│   ├── train_images/                  # 3,662 raw fundus photographs (PNG format)
│   ├── test.csv                       # 1,928 unlabelled Kaggle test records
│   └── test_images/                   # 1,928 unlabelled test images (held-out)
│
├── splits/
│   ├── train.csv                      # 2,562 samples (69.96%) for model training
│   ├── validation.csv                 # 550 samples (15.02%) for model tuning & checkpointing
│   ├── test.csv                       # 550 samples (15.02%) held-out internal benchmark
│   └── split_summary.json             # Verification metrics, distribution & research notes
│
└── processed/
    ├── train/                         # 2,562 cropped and resized images (224x224)
    ├── validation/                    # 550 cropped and resized images (224x224)
    ├── test/                          # 550 cropped and resized images (224x224)
    ├── preprocessing_manifest.csv     # Complete audit trail for all 3,662 images
    ├── preprocessing_errors.csv       # Failure log (0 errors recorded)
    └── preprocessing_config.json      # Preprocessing parameter specifications
```

---

## Exploratory Data Analysis (EDA) Findings

The dataset validation and EDA pipeline executed directly on the actual dataset (`scripts/eda.py`) established the following verified ground-truth metrics:

1. **Total Records:** 3,662 labelled images (100% PNG, 3-channel RGB).
2. **Missing or Corrupt Data:** 0 missing values, 0 duplicate IDs, 0 unreadable images.
3. **Class Distribution:**
   - **Grade 0 (No DR):** 1,805 images (49.29%)
   - **Grade 1 (Mild):** 370 images (10.10%)
   - **Grade 2 (Moderate):** 999 images (27.28%)
   - **Grade 3 (Severe):** 193 images (5.27%)
   - **Grade 4 (Proliferative DR):** 295 images (8.06%)
4. **Resolution Range:**
   - Width: 1,050 px to 4,288 px (Mean: 2,752.7 px)
   - Height: 700 px to 2,848 px (Mean: 1,940.3 px)
   - Aspect Ratio: 1.000 to 1.707 (Mean: 1.419)

---

## Stratified Split Methodology

A two-stage stratified split was performed with `random_seed=42`:
- **Stage 1:** Separate 15% internal test set stratified by `diagnosis` (550 images).
- **Stage 2:** Split remaining 85% with an effective validation fraction of $\frac{0.15}{0.85}$ to yield 550 validation images (15.02%) and 2,562 training images (69.96%).
- **Class Proportions:** Exactly matched across all three splits:
  - Grade 0: Train 49.30%, Val 49.27%, Test 49.27%
  - Grade 1: Train 10.07%, Val 10.18%, Test 10.18%
  - Grade 2: Train 27.28%, Val 27.27%, Test 27.27%
  - Grade 3: Train 5.27%, Val 5.27%, Test 5.27%
  - Grade 4: Train 8.08%, Val 8.00%, Test 8.00%
- **Data Leakage Guarantee:** `len(train ∩ val) = 0`, `len(train ∩ test) = 0`, `len(val ∩ test) = 0`.

---

## How to Run Milestone 2 Scripts

Execute all commands from the project root using the project virtual environment:

```powershell
# 1. Dataset Validation and Exploratory Data Analysis
.\venv\Scripts\python.exe scripts\eda.py

# 2. Stratified Dataset Splitting
.\venv\Scripts\python.exe scripts\split_dataset.py

# 3. Batch Image Preprocessing (224x224)
.\venv\Scripts\python.exe scripts\preprocess.py

# 4. Automated Test Verification
.\venv\Scripts\python.exe -m pytest tests\test_preprocessing.py -v
```
