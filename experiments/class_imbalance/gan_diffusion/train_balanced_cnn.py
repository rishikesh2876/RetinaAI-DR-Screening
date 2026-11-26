"""Train EfficientNet-B0 on the DDPM-Balanced Retinal Dataset (6,315 Images)."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.class_imbalance.cnn_trainer import train_cnn_experiment
from src.utils.logger import get_logger

logger = get_logger("TrainBalancedCNN")


def main():
    balanced_csv = PROJECT_ROOT / "data" / "processed" / "class_imbalance" / "gan_diffusion" / "balanced_train.csv"
    checkpoint_path = PROJECT_ROOT / "checkpoints" / "class_imbalance" / "gan_diffusion" / "best_model.pth"
    output_dir = PROJECT_ROOT / "outputs" / "class_imbalance" / "gan_diffusion"

    if not balanced_csv.exists():
        raise FileNotFoundError(f"Balanced train CSV not found: {balanced_csv}")

    metrics = train_cnn_experiment(
        experiment_name="DDPM_Balanced_CNN",
        train_df_or_path=balanced_csv,
        checkpoint_save_path=checkpoint_path,
        output_dir=output_dir,
        batch_size=16,
        stage1_epochs=3,
        stage2_epochs=12,
        early_stopping_patience=5,
    )
    print("\n=== DDPM Balanced CNN Training Complete ===")
    print(f"Validation Macro F1: {metrics['best_val_macro_f1']}")
    print(f"Validation QWK: {metrics['best_val_qwk']}")
    print(f"Peak VRAM: {metrics['peak_vram_mb']} MB")
    print(f"Duration: {metrics['training_duration_seconds']}s\n")


if __name__ == "__main__":
    main()
