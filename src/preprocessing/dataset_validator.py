"""Dataset validation module for RetinaAI.

Validates the integrity, schema, and completeness of tabular labels and retinal image files.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd
from PIL import Image

from src.utils.constants import DR_CLASS_MAPPING, SUPPORTED_IMAGE_EXTENSIONS
from src.utils.logger import get_logger

logger = get_logger("DatasetValidator")


class DatasetValidationError(Exception):
    """Custom exception raised when critical dataset validation fails."""
    pass


class DatasetValidator:
    """Validates labelled APTOS fundus datasets against disk files."""

    def __init__(
        self,
        csv_path: Path,
        image_dir: Path,
        required_columns: Optional[List[str]] = None,
        valid_labels: Optional[Set[int]] = None,
    ):
        self.csv_path = Path(csv_path)
        self.image_dir = Path(image_dir)
        self.required_columns = required_columns or ["id_code", "diagnosis"]
        self.valid_labels = valid_labels or set(DR_CLASS_MAPPING.keys())

    def validate(self, sample_decode_count: Optional[int] = None) -> Dict[str, Any]:
        """Runs the complete suite of dataset validation checks.
        
        Args:
            sample_decode_count: Number of images to decode. If None, decodes all images.
            
        Returns:
            Dictionary containing comprehensive audit results.
        """
        logger.info(f"Starting dataset validation for CSV: {self.csv_path}")
        report: Dict[str, Any] = {
            "csv_exists": False,
            "image_dir_exists": False,
            "total_csv_records": 0,
            "unique_image_ids": 0,
            "duplicate_image_ids": [],
            "missing_values": {},
            "required_columns_present": False,
            "missing_columns": [],
            "invalid_labels": [],
            "class_distribution": {},
            "missing_image_files": [],
            "unexpected_image_files": [],
            "corrupt_images": [],
            "image_formats": {},
            "dimensions_sample": [],
            "validation_passed": False,
            "issues": [],
        }

        # 1. Verify existence of paths
        if not self.csv_path.is_file():
            report["issues"].append(f"CSV file not found: {self.csv_path}")
            logger.error(report["issues"][-1])
            return report
        report["csv_exists"] = True

        if not self.image_dir.is_dir():
            report["issues"].append(f"Image directory not found: {self.image_dir}")
            logger.error(report["issues"][-1])
            return report
        report["image_dir_exists"] = True

        # 2. Load and inspect CSV schema
        try:
            df = pd.read_csv(self.csv_path)
            report["total_csv_records"] = len(df)
        except Exception as e:
            report["issues"].append(f"Failed to load CSV: {e}")
            logger.error(report["issues"][-1])
            return report

        missing_cols = [c for c in self.required_columns if c not in df.columns]
        if missing_cols:
            report["missing_columns"] = missing_cols
            report["issues"].append(f"Missing required columns in CSV: {missing_cols}")
        else:
            report["required_columns_present"] = True

        # Check for missing values in required columns
        for col in self.required_columns:
            if col in df.columns:
                null_count = int(df[col].isnull().sum())
                if null_count > 0:
                    report["missing_values"][col] = null_count
                    report["issues"].append(f"Column '{col}' contains {null_count} missing values.")

        # Check for duplicate IDs
        if "id_code" in df.columns:
            duplicates = df[df.duplicated(subset=["id_code"], keep=False)]["id_code"].unique().tolist()
            report["duplicate_image_ids"] = duplicates
            report["unique_image_ids"] = int(df["id_code"].nunique())
            if duplicates:
                report["issues"].append(f"Found {len(duplicates)} duplicate image IDs in CSV.")

        # Check for invalid diagnosis labels
        if "diagnosis" in df.columns:
            unique_labels = set(df["diagnosis"].dropna().unique())
            invalid = [val for val in unique_labels if val not in self.valid_labels]
            if invalid:
                report["invalid_labels"] = invalid
                report["issues"].append(f"Found invalid diagnosis labels: {invalid}")

            # Record class distribution
            class_counts = df["diagnosis"].value_counts().to_dict()
            report["class_distribution"] = {
                int(k): int(v) for k, v in class_counts.items() if pd.notnull(k)
            }

        # 3. Check 1-to-1 mapping between CSV and image files on disk
        csv_ids = set(df["id_code"].dropna().astype(str).tolist())
        disk_files = {p.stem: p for p in self.image_dir.iterdir() if p.is_file() and p.name != ".gitkeep"}

        missing_on_disk = [img_id for img_id in csv_ids if img_id not in disk_files]
        unexpected_on_disk = [stem for stem in disk_files.keys() if stem not in csv_ids]

        report["missing_image_files"] = missing_on_disk
        report["unexpected_image_files"] = unexpected_on_disk

        if missing_on_disk:
            report["issues"].append(f"{len(missing_on_disk)} CSV records have no corresponding image on disk.")
        if unexpected_on_disk:
            report["issues"].append(f"{len(unexpected_on_disk)} image files exist on disk with no CSV record.")

        # 4. Check image readability, decoding, and formats
        images_to_check = list(disk_files.values())
        if sample_decode_count is not None and sample_decode_count < len(images_to_check):
            images_to_check = images_to_check[:sample_decode_count]

        format_counts: Dict[str, int] = {}
        corrupt_files: List[str] = []

        logger.info(f"Decoding and validating {len(images_to_check)} image files...")
        for img_path in images_to_check:
            ext = img_path.suffix.lower()
            if ext not in SUPPORTED_IMAGE_EXTENSIONS:
                report["issues"].append(f"Unsupported image extension '{ext}': {img_path.name}")
            try:
                with Image.open(img_path) as img:
                    img.verify()
                # Re-open for mode/size check since verify closes/invalidates the file descriptor
                with Image.open(img_path) as img:
                    fmt = img.format or ext.replace(".", "").upper()
                    format_counts[fmt] = format_counts.get(fmt, 0) + 1
                    if len(report["dimensions_sample"]) < 20:
                        report["dimensions_sample"].append({
                            "id_code": img_path.stem,
                            "width": img.width,
                            "height": img.height,
                            "mode": img.mode,
                        })
            except Exception as e:
                corrupt_files.append(f"{img_path.name}: {e}")

        report["image_formats"] = format_counts
        report["corrupt_images"] = corrupt_files
        if corrupt_files:
            report["issues"].append(f"Found {len(corrupt_files)} corrupt/unreadable images.")

        report["validation_passed"] = len(report["issues"]) == 0
        if report["validation_passed"]:
            logger.info("Dataset validation passed successfully with 0 critical issues.")
        else:
            logger.warning(f"Dataset validation completed with {len(report['issues'])} issues noted.")

        return report

    def save_report(self, report: Dict[str, Any], output_path: Path) -> None:
        """Saves validation report as a structured JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Validation report saved to {output_path}")
