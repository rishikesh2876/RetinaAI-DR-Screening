"""Random Undersampling Dataset Generator for RetinaAI Class Imbalance Experiment.

Reduces classes towards minority class count (Grade 4 count = 207) using deterministic seed 42.
Ensures zero duplicates, non-replacement sampling, and leaves validation/test splits untouched.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.constants import DR_CLASS_MAPPING, DEFAULT_RANDOM_SEED
from src.utils.logger import get_logger

logger = get_logger("RandomUndersampling")


def create_undersampled_dataset(
    train_csv_path: Path = PROJECT_ROOT / "data" / "splits" / "train.csv",
    output_dir: Path = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "undersampling",
    random_seed: int = DEFAULT_RANDOM_SEED,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if not train_csv_path.exists():
        raise FileNotFoundError(f"Training split not found: {train_csv_path}")

    train_df = pd.read_csv(train_csv_path)
    logger.info(f"Loaded original training split: {len(train_df)} images.")

    class_counts = train_df["diagnosis"].value_counts().sort_index().to_dict()
    logger.info(f"Original class counts: {class_counts}")

    # Grade 4 count as target
    grade_4_count = int(class_counts.get(4, 0))
    target_count = grade_4_count
    logger.info(f"Target count per class based on Grade 4: {target_count}")

    summary_records = []
    selected_subsets = []

    for grade in range(5):
        orig_count = int(class_counts.get(grade, 0))
        grade_df = train_df[train_df["diagnosis"] == grade].copy()

        if orig_count > target_count:
            # Undersample without replacement
            sampled_df = grade_df.sample(n=target_count, random_state=random_seed, replace=False)
            method = "undersampled"
        else:
            # Retain all available samples (e.g. Grade 3 with 135 samples, Grade 4 with 207 samples)
            # strictly no duplication per instructions
            sampled_df = grade_df.copy()
            method = "retained_all"

        selected_count = len(sampled_df)
        selected_subsets.append(sampled_df)

        summary_records.append({
            "grade": grade,
            "class_name": DR_CLASS_MAPPING[grade],
            "original_count": orig_count,
            "target_count": target_count,
            "selected_count": selected_count,
            "reduction_percentage": round(100.0 * (orig_count - selected_count) / orig_count, 2) if orig_count > 0 else 0.0,
            "selection_method": method,
        })
        logger.info(
            f"Grade {grade} ({DR_CLASS_MAPPING[grade]}): {orig_count} -> {selected_count} ({method})"
        )

    balanced_df = pd.concat(selected_subsets, ignore_index=True)
    # Shuffle deterministically
    balanced_df = balanced_df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Verification assertions
    assert len(balanced_df["id_code"].unique()) == len(balanced_df), "Duplicate images detected in undersampled set!"
    assert balanced_df["id_code"].isin(train_df["id_code"]).all(), "Non-training images detected in undersampled set!"

    # Save balanced dataset
    balanced_csv_path = output_dir / "balanced_train.csv"
    balanced_df.to_csv(balanced_csv_path, index=False)
    logger.info(f"Saved balanced training dataset to {balanced_csv_path} (Total: {len(balanced_df)} samples)")

    # Save selected images tracking
    selected_images_path = output_dir / "selected_images.csv"
    selected_df = balanced_df[["id_code", "diagnosis"]].copy()
    selected_df["class_name"] = selected_df["diagnosis"].map(DR_CLASS_MAPPING)
    selected_df.to_csv(selected_images_path, index=False)
    logger.info(f"Saved selected images to {selected_images_path}")

    # Save summary CSV
    summary_df = pd.DataFrame(summary_records)
    summary_path = output_dir / "undersampling_count_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"Saved count summary to {summary_path}")

    print("\n=== Undersampling Summary ===")
    print(summary_df.to_string(index=False))
    print(f"Total Undersampled Training Samples: {len(balanced_df)}\n")


if __name__ == "__main__":
    create_undersampled_dataset()
