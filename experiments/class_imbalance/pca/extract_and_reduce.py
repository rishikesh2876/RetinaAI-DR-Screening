"""PCA Feature Extraction and Cosine Similarity-Based Image Reduction for RetinaAI.

Extracts 1280-dimensional embeddings from trained EfficientNet-B0 for training images,
fits PCA (evaluating 512, 256, and 128 components), and removes redundant samples within
each DR grade at cosine similarity thresholds 0.90, 0.95, and 0.98.
Strictly verifies: Original Images (2,562) = Preserved Images + Removed Images.
"""

from pathlib import Path
import sys
from typing import Tuple
import pickle
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
import torchvision.transforms as T

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.model_loader import load_trained_cnn
from src.models.model_utils import get_validation_transforms
from src.utils.constants import DEFAULT_RANDOM_SEED, DR_CLASS_MAPPING, NUM_CLASSES
from src.utils.logger import get_logger

logger = get_logger("PCAReduction")


def extract_features(
    model: nn.Module,
    train_df: pd.DataFrame,
    img_dir: Path,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Extracts 1280-dim feature vectors from model.backbone before the classification head."""
    model.eval()
    transform = get_validation_transforms()

    # EfficientNet-B0: features + avgpool
    class FeatureExtractor(nn.Module):
        def __init__(self, base_model):
            super().__init__()
            self.features = base_model.backbone.features
            self.avgpool = base_model.backbone.avgpool

        def forward(self, x):
            x = self.features(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return x

    extractor = FeatureExtractor(model).to(device)
    extractor.eval()

    all_features = []
    num_samples = len(train_df)
    logger.info(f"Extracting 1280-dim features for {num_samples} training images...")

    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch_rows = train_df.iloc[i : i + batch_size]
            batch_tensors = []
            for _, row in batch_rows.iterrows():
                p = img_dir / f"{row['id_code']}.png"
                with Image.open(p) as img:
                    t = transform(img.convert("RGB"))
                batch_tensors.append(t)
            batch_tensor = torch.stack(batch_tensors).to(device)
            feats = extractor(batch_tensor).cpu().numpy()
            all_features.append(feats)

    features_matrix = np.concatenate(all_features, axis=0)
    logger.info(f"Feature extraction complete. Shape: {features_matrix.shape}")
    return features_matrix


def run_pca_reduction(
    pca_output_dir: Path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "pca",
    thresholds: Tuple[float, ...] = (0.90, 0.95, 0.98),
    component_choices: Tuple[int, ...] = (512, 256, 128),
    selected_components: int = 256,
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> None:
    pca_output_dir.mkdir(parents=True, exist_ok=True)
    (pca_output_dir / "reports").mkdir(parents=True, exist_ok=True)

    # 1. Load train split and CNN checkpoint
    train_csv_path = PROJECT_ROOT / "data" / "splits" / "train.csv"
    train_df = pd.read_csv(train_csv_path)
    img_dir = PROJECT_ROOT / "data" / "processed" / "train"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "cnn" / "best_model.pth"
    cnn_model = load_trained_cnn(checkpoint_path, device=device)

    # 2. Extract features
    features_1280 = extract_features(cnn_model, train_df, img_dir, device=device)

    # 3. Fit PCA across multiple component counts and record explained variance
    pca_variance_report = []
    pca_models = {}

    for n_comp in component_choices:
        pca = PCA(n_components=n_comp, random_state=random_seed)
        pca.fit(features_1280)
        exp_var = float(np.sum(pca.explained_variance_ratio_))
        pca_variance_report.append({
            "n_components": n_comp,
            "total_explained_variance_ratio": round(exp_var, 4),
            "percentage_explained": round(exp_var * 100.0, 2),
        })
        pca_models[n_comp] = pca
        logger.info(f"PCA ({n_comp} components) explained variance: {exp_var * 100.0:.2f}%")

    var_df = pd.DataFrame(pca_variance_report)
    var_df.to_csv(pca_output_dir / "reports" / "pca_variance_analysis.csv", index=False)

    # Save chosen PCA model and reduced features
    chosen_pca = pca_models[selected_components]
    reduced_features = chosen_pca.transform(features_1280)
    with open(pca_output_dir / "pca_model.pkl", "wb") as f:
        pickle.dump(chosen_pca, f)
    np.save(pca_output_dir / "reduced_features.npy", reduced_features)
    logger.info(f"Saved chosen PCA model ({selected_components} comps) and reduced features ({reduced_features.shape}).")

    # 4. Perform cosine similarity reduction within each DR grade for each threshold
    all_summary_records = []
    all_gradewise_records = []
    all_similarity_pairs = []

    # Map image index to row
    train_df["feat_idx"] = np.arange(len(train_df))

    for thresh in thresholds:
        logger.info(f"\n--- Processing Similarity Reduction for Threshold {thresh} ---")
        preserved_indices = []
        removed_indices = []
        similarity_details = []

        for grade in range(NUM_CLASSES):
            grade_sub = train_df[train_df["diagnosis"] == grade].copy()
            grade_indices = grade_sub["feat_idx"].values
            grade_features = reduced_features[grade_indices]

            sim_matrix = cosine_similarity(grade_features)
            n_grade = len(grade_indices)

            # Greedy redundant removal: retain representative, discard similar
            # Sort or iterate deterministically
            is_removed = np.zeros(n_grade, dtype=bool)

            for i in range(n_grade):
                if is_removed[i]:
                    continue
                # i is kept as representative
                rep_idx = grade_indices[i]
                rep_id = train_df.iloc[rep_idx]["id_code"]

                for j in range(i + 1, n_grade):
                    if not is_removed[j]:
                        sim_score = sim_matrix[i, j]
                        if sim_score >= thresh:
                            is_removed[j] = True
                            rem_idx = grade_indices[j]
                            rem_id = train_df.iloc[rem_idx]["id_code"]
                            similarity_details.append({
                                "threshold": thresh,
                                "grade": grade,
                                "class_name": DR_CLASS_MAPPING[grade],
                                "preserved_representative": rep_id,
                                "removed_image": rem_id,
                                "cosine_similarity": round(float(sim_score), 4),
                            })

            grade_preserved = [grade_indices[k] for k in range(n_grade) if not is_removed[k]]
            grade_removed = [grade_indices[k] for k in range(n_grade) if is_removed[k]]

            preserved_indices.extend(grade_preserved)
            removed_indices.extend(grade_removed)

            all_gradewise_records.append({
                "threshold": thresh,
                "grade": grade,
                "class_name": DR_CLASS_MAPPING[grade],
                "original_count": n_grade,
                "preserved_count": len(grade_preserved),
                "removed_count": len(grade_removed),
                "removal_percentage": round(100.0 * len(grade_removed) / n_grade, 2),
            })
            logger.info(
                f"Grade {grade} ({DR_CLASS_MAPPING[grade]}): {n_grade} orig -> {len(grade_preserved)} kept, "
                f"{len(grade_removed)} removed ({100.0 * len(grade_removed) / n_grade:.1f}%)"
            )

        # Verification assertion: Original = Preserved + Removed
        assert len(preserved_indices) + len(removed_indices) == len(train_df), (
            f"Count mismatch for threshold {thresh}! "
            f"Preserved ({len(preserved_indices)}) + Removed ({len(removed_indices)}) != Original ({len(train_df)})"
        )
        assert len(set(preserved_indices).intersection(set(removed_indices))) == 0, "Overlapping preserved/removed images!"

        preserved_df = train_df.iloc[preserved_indices][["id_code", "diagnosis"]].copy()
        removed_df = train_df.iloc[removed_indices][["id_code", "diagnosis"]].copy()

        # Save per-threshold preserved and removed datasets
        thresh_str = f"{thresh:.2f}"
        preserved_path = pca_output_dir / f"preserved_images_thresh_{thresh_str}.csv"
        removed_path = pca_output_dir / f"removed_images_thresh_{thresh_str}.csv"
        preserved_df.to_csv(preserved_path, index=False)
        removed_df.to_csv(removed_path, index=False)

        all_summary_records.append({
            "threshold": thresh,
            "pca_components": selected_components,
            "explained_variance_ratio": round(float(np.sum(chosen_pca.explained_variance_ratio_)), 4),
            "original_image_count": len(train_df),
            "preserved_image_count": len(preserved_df),
            "removed_image_count": len(removed_df),
            "overall_removal_percentage": round(100.0 * len(removed_df) / len(train_df), 2),
            "verified_exact_sum": True,
        })
        all_similarity_pairs.extend(similarity_details)

    # Save global summaries required by specifications
    # Default preserved_images.csv and removed_images.csv (using 0.95 as representative or multi-threshold combined)
    # Also save the exact names requested: preserved_images.csv, removed_images.csv
    # We will copy or save 0.95 as the reference preserved_images.csv and also keep threshold specific CSVs
    ref_preserved = pd.read_csv(pca_output_dir / "preserved_images_thresh_0.95.csv")
    ref_removed = pd.read_csv(pca_output_dir / "removed_images_thresh_0.95.csv")
    ref_preserved.to_csv(pca_output_dir / "preserved_images.csv", index=False)
    ref_removed.to_csv(pca_output_dir / "removed_images.csv", index=False)

    pd.DataFrame(all_summary_records).to_csv(pca_output_dir / "pca_image_count_summary.csv", index=False)
    pd.DataFrame(all_gradewise_records).to_csv(pca_output_dir / "pca_grade_wise_summary.csv", index=False)
    pd.DataFrame(all_similarity_pairs).to_csv(pca_output_dir / "similarity_scores.csv", index=False)

    logger.info(f"\nSaved all PCA reduction outputs to {pca_output_dir}")
    print("\n=== PCA Image Reduction Overall Summary ===")
    print(pd.DataFrame(all_summary_records).to_string(index=False))
    print("\n=== PCA Grade-Wise Summary ===")
    print(pd.DataFrame(all_gradewise_records).to_string(index=False))


if __name__ == "__main__":
    run_pca_reduction()
