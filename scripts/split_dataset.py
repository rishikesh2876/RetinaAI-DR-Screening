"""Stratified Dataset Splitting for RetinaAI.

Partitions the labelled APTOS 2019 dataset into:
- 70% Training
- 15% Validation
- 15% Internal Test (Held-out until final benchmarking)

Uses a deterministic two-stage stratified split with seed 42.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.constants import DEFAULT_RANDOM_SEED, DR_CLASS_MAPPING
from src.utils.logger import get_logger

logger = get_logger("DatasetSplitter")


def create_stratified_splits(
    input_csv_path: Path = Path("data/raw/train.csv"),
    output_dir: Path = Path("data/splits"),
    random_seed: int = DEFAULT_RANDOM_SEED,
    test_ratio: float = 0.15,
    val_ratio: float = 0.15,
) -> Dict[str, Any]:
    """Generates two-stage stratified train, validation, and test splits.
    
    Args:
        input_csv_path: Path to raw train.csv containing id_code and diagnosis.
        output_dir: Directory where split CSVs and summary JSON will be stored.
        random_seed: Deterministic random seed (default 42).
        test_ratio: Proportion for internal test set (default 0.15).
        val_ratio: Proportion for validation set (default 0.15).
        
    Returns:
        Dictionary containing detailed split metrics and verification status.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Loading raw dataset from {input_csv_path}")

    df = pd.read_csv(input_csv_path)
    total_samples = len(df)
    logger.info(f"Total dataset records: {total_samples}")

    # Verify input integrity
    if "id_code" not in df.columns or "diagnosis" not in df.columns:
        raise ValueError("Input CSV must contain 'id_code' and 'diagnosis' columns.")

    if df["id_code"].duplicated().any():
        raise ValueError("Duplicate image IDs detected in source dataset.")

    # Stage 1: Stratified split to separate held-out internal test set (15%)
    df_rem, df_test = train_test_split(
        df,
        test_size=test_ratio,
        stratify=df["diagnosis"],
        random_state=random_seed,
        shuffle=True,
    )

    # Stage 2: Stratified split on remaining 85% to produce validation (15% of total) and train (70%)
    # Effective val_size relative to remaining = val_ratio / (1.0 - test_ratio)
    effective_val_ratio = val_ratio / (1.0 - test_ratio)
    df_train, df_val = train_test_split(
        df_rem,
        test_size=effective_val_ratio,
        stratify=df_rem["diagnosis"],
        random_state=random_seed,
        shuffle=True,
    )

    # Sort each split by id_code for clean determinism
    df_train = df_train.sort_values(by="id_code").reset_index(drop=True)
    df_val = df_val.sort_values(by="id_code").reset_index(drop=True)
    df_test = df_test.sort_values(by="id_code").reset_index(drop=True)

    # 3. Rigorous Split Integrity Verification
    train_ids = set(df_train["id_code"])
    val_ids = set(df_val["id_code"])
    test_ids = set(df_test["id_code"])

    overlap_train_val = train_ids.intersection(val_ids)
    overlap_train_test = train_ids.intersection(test_ids)
    overlap_val_test = val_ids.intersection(test_ids)

    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise RuntimeError(
            f"Data leakage detected! Overlaps: "
            f"Train-Val: {len(overlap_train_val)}, "
            f"Train-Test: {len(overlap_train_test)}, "
            f"Val-Test: {len(overlap_val_test)}"
        )

    all_split_ids = train_ids.union(val_ids).union(test_ids)
    if len(all_split_ids) != total_samples:
        raise RuntimeError(
            f"ID count mismatch: {len(all_split_ids)} split IDs vs {total_samples} source IDs."
        )

    logger.info("Split integrity check passed: 0 leakage, 0 missing IDs.")

    # 4. Save CSV files
    train_csv_path = output_dir / "train.csv"
    val_csv_path = output_dir / "validation.csv"
    test_csv_path = output_dir / "test.csv"

    df_train[["id_code", "diagnosis"]].to_csv(train_csv_path, index=False)
    df_val[["id_code", "diagnosis"]].to_csv(val_csv_path, index=False)
    df_test[["id_code", "diagnosis"]].to_csv(test_csv_path, index=False)

    logger.info(f"Saved: {train_csv_path} ({len(df_train)} rows)")
    logger.info(f"Saved: {val_csv_path} ({len(df_val)} rows)")
    logger.info(f"Saved: {test_csv_path} ({len(df_test)} rows)")

    # 5. Compile split distribution summary
    def get_class_dist(subset_df: pd.DataFrame) -> Dict[str, Any]:
        counts = subset_df["diagnosis"].value_counts().sort_index().to_dict()
        total = len(subset_df)
        dist = {}
        for g in range(5):
            c = int(counts.get(g, 0))
            pct = round((c / total) * 100, 2) if total > 0 else 0.0
            dist[f"Grade_{g}_{DR_CLASS_MAPPING[g]}"] = {
                "count": c,
                "percentage": pct,
            }
        return dist

    summary: Dict[str, Any] = {
        "dataset_name": "APTOS 2019 Blindness Detection",
        "random_seed": random_seed,
        "total_samples": total_samples,
        "split_ratios_target": {"train": 0.70, "validation": 0.15, "test": 0.15},
        "split_counts": {
            "train": len(df_train),
            "validation": len(df_val),
            "test": len(df_test),
        },
        "split_percentages_actual": {
            "train": round((len(df_train) / total_samples) * 100, 2),
            "validation": round((len(df_val) / total_samples) * 100, 2),
            "test": round((len(df_test) / total_samples) * 100, 2),
        },
        "class_distributions": {
            "train": get_class_dist(df_train),
            "validation": get_class_dist(df_val),
            "test": get_class_dist(df_test),
        },
        "leakage_verification": {
            "train_val_overlap": len(overlap_train_val),
            "train_test_overlap": len(overlap_train_test),
            "val_test_overlap": len(overlap_val_test),
            "total_assigned": len(all_split_ids),
            "integrity_passed": True,
        },
        "research_limitations": (
            "The public APTOS 2019 dataset does not disclose patient identifiers (patient_id). "
            "Consequently, this split is performed at the image level rather than the patient level. "
            "If a single patient contributed images of both eyes, those images could potentially reside "
            "in different splits. This standard limitation of the APTOS competition dataset is documented "
            "for academic transparency."
        ),
    }

    summary_path = output_dir / "split_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved split summary to {summary_path}")
    return summary


if __name__ == "__main__":
    create_stratified_splits()
