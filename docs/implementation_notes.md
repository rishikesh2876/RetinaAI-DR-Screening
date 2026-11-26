# RetinaAI: Implementation Notes

## Key Design Principles

1. **Modularity & Decoupling:** Image loading, border cropping, tensor transforms, and dataset splitting are implemented in dedicated modules under `src/preprocessing/` and `src/utils/`.
2. **Deterministic Reproducibility:** Fixed random seeds (`seed=42`) across data splitting and inference pipelines ensure exact parity across runs.
3. **Conservative Anatomical Preservation:** The dark-border cropping routine uses a conservative intensity threshold (`threshold=10`) with a 1% safety boundary padding. Aggressive histogram normalization (e.g., CLAHE) and Ben Graham filtering were excluded from the primary pipeline to prevent contrast-induced diagnostic artifacts.
4. **Offline vs. Tensor Normalization:** Saved images in `data/processed/` are preserved as standard `uint8` [0, 255] RGB files. ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) is strictly applied during tensor transformation in `src/preprocessing/transforms.py`.
5. **Windows Path Portability:** All file path operations use `pathlib.Path` to guarantee platform independence.

---

## Data Leakage Prevention Guarantees

- **Disjoint Partitioning:** Automated verification verifies that the intersection of image IDs between train, validation, and internal test sets is strictly empty:
  $$\text{Train} \cap \text{Validation} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Validation} \cap \text{Test} = \emptyset$$
- **Held-Out Internal Test Set:** The test set (`data/splits/test.csv`) contains 550 samples that must remain strictly held-out until final evaluation. It must never be used for learning rate scheduling, model checkpoint selection, or early stopping.
- **Normalization Boundaries:** Dataset statistics (e.g., class weights) are computed exclusively on the training split to avoid distribution leakage into validation or testing phases.

---

## Research Limitation: Image-Level Splitting

> [!IMPORTANT]
> **Lack of Patient Identifiers in Public APTOS 2019:**  
> The public Kaggle APTOS 2019 dataset provides only `id_code` (image identifier) and `diagnosis`. It does **not** disclose `patient_id` or indicate whether pairs of images belong to the left and right eyes of the same individual.
> 
> As a consequence, our 70/15/15 stratified split is performed at the **image level** rather than the **patient level**. In academic research, if an individual patient contributed bilateral retinal images, there is a theoretical possibility that one eye appears in the training set and the contralateral eye in the test set. This is an inherent constraint of the public APTOS benchmark and is explicitly documented here for research integrity.

---

## Raw vs. Preprocessed Model Evaluation Protocol

In Milestone 3 and subsequent experiments, two parallel experimental tracks will be evaluated to quantify the clinical benefit of preprocessing:

| Parameter | Condition A: Raw Benchmark | Condition B: Preprocessed Pipeline |
| :--- | :--- | :--- |
| **Data Source** | Raw images in `data/raw/train_images/` directly resized to 224x224 | Preprocessed images from `data/processed/` (cropped + resized) |
| **Data Splits** | Identical `data/splits/` (Train: 2,562, Val: 550, Test: 550) | Identical `data/splits/` (Train: 2,562, Val: 550, Test: 550) |
| **Random Seed** | `seed=42` | `seed=42` |
| **Model Architectures** | EfficientNet-B0 & Vision Transformer (ViT) | EfficientNet-B0 & Vision Transformer (ViT) |
| **Batch Size & LR** | Identical (Batch: 32, AdamW, Cosine Annealing) | Identical (Batch: 32, AdamW, Cosine Annealing) |
| **Primary Metric** | Quadratic Weighted Kappa (QWK) | Quadratic Weighted Kappa (QWK) |
| **Secondary Metrics**| Macro-F1, Multi-class AUC, Accuracy | Macro-F1, Multi-class AUC, Accuracy |

This setup guarantees an ablation study that isolates the performance differential attributable purely to conservative dark-border removal.
