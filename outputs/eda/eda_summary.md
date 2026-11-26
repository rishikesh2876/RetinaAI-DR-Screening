# Exploratory Data Analysis (EDA) Summary Report: RetinaAI

**Dataset:** APTOS 2019 Blindness Detection (Labelled Training Set)  
**Date Generated:** Real runtime execution output  
**Validation Status:** PASSED (0 critical errors)

---

## 1. Dataset Overview

- **Total Labelled Images:** 3662
- **Unique Image Identifiers:** 3662
- **Duplicate Records:** 0
- **Missing Label Values:** 0
- **Corrupted / Unreadable Images:** 0
- **Image File Format:** PNG (3662)

---

## 2. Diabetic Retinopathy Class Distribution

| Grade | Clinical Severity | Image Count | Percentage |
| :---: | :--- | :---: | :---: |
| 0 | No DR | 1805 | 49.29% |
| 1 | Mild | 370 | 10.10% |
| 2 | Moderate | 999 | 27.28% |
| 3 | Severe | 193 | 5.27% |
| 4 | Proliferative DR | 295 | 8.06% |

**Key Clinical Finding:** The dataset exhibits substantial class imbalance. Grade 0 (No DR) constitutes 49.3% of the total volume, while Grade 3 (Severe DR) accounts for only 5.3%. Stratified sampling and class-weighted loss functions will be essential during model training to avoid majority-class bias.

---

## 3. Image Dimensions & Aspect Ratio Analysis

- **Width Range:** 474 px to 4288 px (Mean: 2015.2 px)
- **Height Range:** 358 px to 2848 px (Mean: 1526.8 px)
- **Mean Aspect Ratio (W/H):** 1.284
- **Aspect Ratio Range:** 1.000 to 1.506

**Observations:**
1. Raw images originate from multiple camera systems and resolutions (e.g., 1050x700, 2416x1488, 3216x2136, 4288x2848).
2. Large unilluminated black margins exist on horizontal perimeters.
3. Standardized circular/dark-border cropping and bicubic/Lanczos resizing to 224x224 are required to homogenize inputs for CNN and Vision Transformer backbones.

---

## 4. Visual Artifacts Generated

1. `outputs/eda/class_distribution.png`: Bar chart displaying class frequencies and percentages.
2. `outputs/eda/class_distribution.csv`: Machine-readable class statistics.
3. `outputs/eda/image_dimensions.csv`: Per-image resolution and aspect ratio database.
4. `outputs/eda/image_dimension_distribution.png`: Scatter plot and aspect ratio histogram.
5. `outputs/eda/sample_images.png`: 5-class visual clinical comparison grid.
6. `outputs/eda/validation_report.json`: JSON output of all schema, decode, and file integrity checks.
