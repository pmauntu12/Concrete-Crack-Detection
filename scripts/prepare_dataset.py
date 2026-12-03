import argparse
import sys
from pathlib import Path
from typing import List, Dict
import cv2
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import (
    CLASS_NAMES,
    DATASET_STAGES,
    DEMO_DATASET_DIR,
    METADATA_CSV,
    RANDOM_SEED,
    RAW_DATASET_DIR,
    SDNET_FOLDER_MAP,
    ensure_directories,
)


def generate_synthetic_demo_dataset(target_dir: Path, per_class_per_surface: int = 20) -> None:
    """Create synthetic 256x256 concrete images so users can test the full pipeline immediately."""
    rng = np.random.default_rng(RANDOM_SEED)
    print(f"[Demo] Generating synthetic concrete images inside {target_dir} ...")

    for (surface_dir, class_dir), (_, label) in SDNET_FOLDER_MAP.items():
        out_dir = target_dir / surface_dir / class_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class_per_surface):
            # Base textured concrete background
            base = rng.normal(145, 16, (256, 256, 3)).clip(80, 215).astype(np.uint8)
            base = cv2.GaussianBlur(base, (3, 3), 0.7)
            if label == 1:
                # Draw realistic jagged dark crack
                x, y = int(rng.integers(10, 60)), int(rng.integers(20, 236))
                pts = [(x, y)]
                while x < 246:
                    x += int(rng.integers(8, 22))
                    y = int(np.clip(y + rng.integers(-18, 19), 8, 248))
                    pts.append((x, y))
                for p1, p2 in zip(pts[:-1], pts[1:]):
                    thickness = int(rng.integers(1, 4))
                    cv2.line(base, p1, p2, (28, 28, 30), thickness=thickness, lineType=cv2.LINE_AA)
            img_path = out_dir / f"demo_{class_dir}_{i:04d}.jpg"
            cv2.imwrite(str(img_path), base)


def scan_sdnet_directory(raw_root: Path) -> pd.DataFrame:
    """Scan SDNET2018 folder hierarchy (D/P/W -> CD/UD/PC/PU/WC/WU)."""
    records: List[Dict[str, object]] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for (surface_dir, class_dir), (surface_name, label) in SDNET_FOLDER_MAP.items():
        folder = raw_root / surface_dir / class_dir
        if not folder.exists():
            continue
        for file_path in sorted(folder.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in exts:
                records.append({
                    "filepath": str(file_path.resolve()),
                    "surface_type": surface_name,
                    "folder": class_dir,
                    "label": label,
                    "label_name": CLASS_NAMES[label],
                })

    return pd.DataFrame(records)


def apply_stage_sampling(df: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Sample balanced-controlled subset according to the 3-stage dataset plan."""
    cfg = DATASET_STAGES[stage]
    crack_df = df[df["label"] == 1]
    no_crack_df = df[df["label"] == 0]

    n_crack = len(crack_df) if cfg["crack"] is None else min(cfg["crack"], len(crack_df))
    n_no_crack = len(no_crack_df) if cfg["no_crack"] is None else min(cfg["no_crack"], len(no_crack_df))

    sampled_crack = crack_df.sample(n=n_crack, random_state=RANDOM_SEED)
    sampled_no_crack = no_crack_df.sample(n=n_no_crack, random_state=RANDOM_SEED)

    combined = pd.concat([sampled_crack, sampled_no_crack], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SDNET2018 dataset metadata.")
    parser.add_argument(
        "--stage",
        choices=list(DATASET_STAGES.keys()),
        default="initial",
        help="Dataset size preset: initial (3k), development (9k), final (25.4k), or all.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic concrete images to verify the pipeline without SDNET2018.",
    )
    parser.add_argument(
        "--demo-count",
        type=int,
        default=40,
        help="Synthetic images per class per surface when --demo is enabled.",
    )
    args = parser.parse_args()

    ensure_directories()

    if args.demo:
        generate_synthetic_demo_dataset(DEMO_DATASET_DIR, per_class_per_surface=args.demo_count)
        raw_root = DEMO_DATASET_DIR
        stage = "all"
    else:
        raw_root = RAW_DATASET_DIR
        stage = args.stage

    df = scan_sdnet_directory(raw_root)
    if df.empty:
        print("\n[ERROR] No SDNET2018 images found!")
        print(f"Expected folders inside: {RAW_DATASET_DIR}")
        print("  D/CD, D/UD, P/PC, P/PU, W/WC, W/WU")
        print("\nTip: Download SDNET2018.zip, extract D, P, W into dataset/raw/SDNET2018/")
        print("Or run with --demo to test the pipeline immediately: python scripts/prepare_dataset.py --demo")
        sys.exit(1)

    print(f"[Dataset] Found {len(df)} total images in {raw_root}")
    print(df["label_name"].value_counts().to_string())

    sampled_df = apply_stage_sampling(df, stage)
    sampled_df.to_csv(METADATA_CSV, index=False)
    print(f"\n[Dataset] Saved stage='{stage}' ({len(sampled_df)} images) to {METADATA_CSV}")
    print(sampled_df["label_name"].value_counts().to_string())


if __name__ == "__main__":
    main()
