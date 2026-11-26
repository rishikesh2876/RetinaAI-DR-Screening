"""Unit and integration tests for RetinaAI dataset validation and preprocessing pipeline."""

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from src.preprocessing.dataset_validator import DatasetValidator
from src.preprocessing.image_preprocessing import (
    ImageProcessingError,
    crop_dark_borders,
    load_retinal_image,
    preprocess_image,
    preprocess_image_with_intermediates,
    resize_image,
)
from src.preprocessing.transforms import (
    denormalize_tensor,
    get_inference_transforms,
    get_tensor_transforms,
)
from src.utils.constants import DEFAULT_IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD


@pytest.fixture
def temp_image(tmp_path: Path) -> Path:
    """Creates a temporary synthetic retinal-like image with black borders."""
    img_path = tmp_path / "sample_fundus.png"
    # Create 400x400 image with black background (0) and illuminated circle
    arr = np.zeros((400, 400, 3), dtype=np.uint8)
    y, x = np.ogrid[:400, :400]
    mask = (x - 200) ** 2 + (y - 200) ** 2 <= 140 ** 2
    arr[mask] = [180, 80, 40]  # Retinal orange/red hue
    img = Image.fromarray(arr, mode="RGB")
    img.save(img_path)
    return img_path


@pytest.fixture
def temp_corrupt_file(tmp_path: Path) -> Path:
    """Creates an invalid non-image file with .png extension."""
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"NOT_A_REAL_PNG_FILE_HEADER_CORRUPTED_BYTES")
    return corrupt_path


# --- Image Loading Tests ---

def test_load_retinal_image_valid(temp_image: Path):
    img = load_retinal_image(temp_image)
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"
    assert img.size == (400, 400)


def test_load_retinal_image_grayscale(tmp_path: Path):
    gray_path = tmp_path / "gray.png"
    Image.fromarray(np.full((100, 100), 128, dtype=np.uint8), mode="L").save(gray_path)
    img = load_retinal_image(gray_path)
    assert img.mode == "RGB"
    assert len(img.getbands()) == 3


def test_load_retinal_image_nonexistent(tmp_path: Path):
    missing_path = tmp_path / "does_not_exist.png"
    with pytest.raises(ImageProcessingError) as exc_info:
        load_retinal_image(missing_path)
    assert "does not exist" in str(exc_info.value)


def test_load_retinal_image_corrupt(temp_corrupt_file: Path):
    with pytest.raises(ImageProcessingError) as exc_info:
        load_retinal_image(temp_corrupt_file)
    assert "Corrupt or unreadable" in str(exc_info.value)


# --- Dark-Border Crop Tests ---

def test_crop_dark_borders_removes_margins(temp_image: Path):
    raw_img = load_retinal_image(temp_image)
    cropped = crop_dark_borders(raw_img)
    # The illuminated circle radius is 140 -> diameter 280, with padding ~285
    # Should be noticeably smaller than 400x400
    assert cropped.width < raw_img.width
    assert cropped.height < raw_img.height
    assert cropped.width >= 280
    assert cropped.height >= 280


def test_crop_dark_borders_all_dark():
    dark_img = Image.fromarray(np.zeros((200, 200, 3), dtype=np.uint8), mode="RGB")
    result = crop_dark_borders(dark_img)
    # Degenerate dark images must safely return original
    assert result.size == (200, 200)


def test_crop_dark_borders_solid_color():
    solid_img = Image.fromarray(np.full((200, 200, 3), 150, dtype=np.uint8), mode="RGB")
    result = crop_dark_borders(solid_img)
    assert result.size == (200, 200)


# --- Resizing & Pipeline Tests ---

def test_resize_image(temp_image: Path):
    raw_img = load_retinal_image(temp_image)
    resized = resize_image(raw_img, target_size=(224, 224))
    assert resized.size == (224, 224)


def test_preprocess_image_end_to_end(temp_image: Path):
    processed = preprocess_image(temp_image, target_size=(224, 224))
    assert isinstance(processed, Image.Image)
    assert processed.size == (224, 224)
    assert processed.mode == "RGB"


def test_preprocess_with_intermediates(temp_image: Path):
    stages = preprocess_image_with_intermediates(temp_image, target_size=(224, 224))
    assert set(stages.keys()) == {"original", "cropped", "resized"}
    assert stages["original"].size == (400, 400)
    assert stages["resized"].size == (224, 224)
    assert stages["cropped"].width <= 400


# --- Tensor Transform Tests ---

def test_inference_tensor_transforms(temp_image: Path):
    img = load_retinal_image(temp_image)
    transform = get_inference_transforms(image_size=DEFAULT_IMAGE_SIZE)
    tensor = transform(img)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32


def test_denormalize_tensor():
    # Create synthetic normalized tensor
    dummy = torch.zeros((3, 10, 10))
    denorm = denormalize_tensor(dummy)
    assert denorm.shape == (3, 10, 10)
    assert (denorm >= 0.0).all() and (denorm <= 1.0).all()


# --- Dataset Validation Module Tests ---

def test_dataset_validator_success(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    df = pd.DataFrame({
        "id_code": ["img_001", "img_002"],
        "diagnosis": [0, 2],
    })
    df.to_csv(csv_path, index=False)

    for img_id in ["img_001", "img_002"]:
        img = Image.new("RGB", (100, 100), color="red")
        img.save(img_dir / f"{img_id}.png")

    validator = DatasetValidator(csv_path=csv_path, image_dir=img_dir)
    report = validator.validate()

    assert report["validation_passed"] is True
    assert report["total_csv_records"] == 2
    assert len(report["missing_image_files"]) == 0
    assert len(report["issues"]) == 0


def test_dataset_validator_missing_image(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    df = pd.DataFrame({
        "id_code": ["img_001", "img_missing"],
        "diagnosis": [0, 1],
    })
    df.to_csv(csv_path, index=False)

    Image.new("RGB", (100, 100), color="blue").save(img_dir / "img_001.png")

    validator = DatasetValidator(csv_path=csv_path, image_dir=img_dir)
    report = validator.validate()

    assert report["validation_passed"] is False
    assert "img_missing" in report["missing_image_files"]


# --- Split Integrity Tests (on generated splits if present) ---

def test_dataset_splits_integrity():
    splits_dir = Path("data/splits")
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "validation.csv"
    test_csv = splits_dir / "test.csv"

    if not (train_csv.exists() and val_csv.exists() and test_csv.exists()):
        pytest.skip("Splits not generated yet; skipping split integrity test.")

    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    train_ids = set(df_train["id_code"])
    val_ids = set(df_val["id_code"])
    test_ids = set(df_test["id_code"])

    # Strict zero-leakage check
    assert len(train_ids & val_ids) == 0, "Leakage between train and validation splits!"
    assert len(train_ids & test_ids) == 0, "Leakage between train and test splits!"
    assert len(val_ids & test_ids) == 0, "Leakage between validation and test splits!"

    # Total samples check (APTOS dataset has 3662 labelled images)
    assert len(train_ids) + len(val_ids) + len(test_ids) == 3662

    # Verify all 5 classes are present in every split
    for split_df, name in [(df_train, "Train"), (df_val, "Val"), (df_test, "Test")]:
        classes_present = set(split_df["diagnosis"].unique())
        assert classes_present == {0, 1, 2, 3, 4}, f"Not all 5 classes present in {name} split!"
