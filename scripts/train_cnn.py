import argparse
import sys
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import BATCH_SIZE, TRAIN_SPLIT_CSV, VAL_SPLIT_CSV, ensure_directories
from src.deep_learning.resnet_model import train_resnet_finetune


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional Phase C: Fine-tune ResNet18 on CPU.")
    parser.add_argument("--epochs", type=int, default=4, help="Total training epochs (default 4).")
    parser.add_argument("--warmup-epochs", type=int, default=1, help="Epochs with frozen backbone (default 1).")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size (default 8).")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate after unfreezing layer4.")
    args = parser.parse_args()

    ensure_directories()

    if not TRAIN_SPLIT_CSV.exists() or not VAL_SPLIT_CSV.exists():
        print("[ERROR] Split CSVs not found. Run prepare_dataset.py and split_dataset.py first.")
        sys.exit(1)

    train_df = pd.read_csv(TRAIN_SPLIT_CSV)
    val_df = pd.read_csv(VAL_SPLIT_CSV)

    train_resnet_finetune(
        train_paths=train_df["filepath"].astype(str).tolist(),
        train_labels=train_df["label"].astype(int).tolist(),
        val_paths=val_df["filepath"].astype(str).tolist(),
        val_labels=val_df["label"].astype(int).tolist(),
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    print("\n[Done] Fine-tuning complete! Re-run extract_features.py to update ResNet18 embeddings.")


if __name__ == "__main__":
    main()
