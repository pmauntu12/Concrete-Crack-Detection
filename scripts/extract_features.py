import argparse
import sys
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import (
    BATCH_SIZE,
    FEATURES_DIR,
    TEST_SPLIT_CSV,
    TRAIN_SPLIT_CSV,
    VAL_SPLIT_CSV,
    ensure_directories,
)
from src.feature_extraction.cnn_features import ResNet18FeatureExtractor
from src.feature_extraction.dip_features import extract_dip_features
from src.preprocessing.image_preprocessing import load_image_rgb


def extract_dip_split(image_paths: List[str], split_name: str) -> np.ndarray:
    rows: List[np.ndarray] = []
    for path in tqdm(image_paths, desc=f"DIP features [{split_name}]", unit="img"):
        rgb = load_image_rgb(path)
        rows.append(extract_dip_features(rgb))
    return np.vstack(rows).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache DIP + ResNet18 features to disk.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="CNN inference batch size (default 8).")
    parser.add_argument("--skip-cnn", action="store_true", help="Only extract handcrafted DIP features.")
    args = parser.parse_args()

    ensure_directories()

    splits = {
        "train": TRAIN_SPLIT_CSV,
        "val": VAL_SPLIT_CSV,
        "test": TEST_SPLIT_CSV,
    }
    for name, csv_path in splits.items():
        if not csv_path.exists():
            print(f"[ERROR] Missing split CSV: {csv_path}. Run `python scripts/split_dataset.py` first.")
            sys.exit(1)

    cnn_extractor = None if args.skip_cnn else ResNet18FeatureExtractor()

    for split_name, csv_path in splits.items():
        df = pd.read_csv(csv_path)
        paths = df["filepath"].astype(str).tolist()
        labels = df["label"].to_numpy(dtype=np.int64)

        np.save(FEATURES_DIR / f"y_{split_name}.npy", labels)

        dip_feats = extract_dip_split(paths, split_name)
        np.save(FEATURES_DIR / f"dip_{split_name}.npy", dip_feats)
        print(f"[Saved] dip_{split_name}.npy -> shape={dip_feats.shape}")

        if cnn_extractor is not None:
            cnn_feats = cnn_extractor.extract_batch_paths(
                paths,
                batch_size=args.batch_size,
                desc=f"ResNet18 [{split_name}]",
            )
            np.save(FEATURES_DIR / f"cnn_{split_name}.npy", cnn_feats)
            print(f"[Saved] cnn_{split_name}.npy -> shape={cnn_feats.shape}")


if __name__ == "__main__":
    main()
