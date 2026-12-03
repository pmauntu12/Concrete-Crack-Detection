import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import (
    METADATA_CSV,
    RANDOM_SEED,
    TEST_RATIO,
    TEST_SPLIT_CSV,
    TRAIN_RATIO,
    TRAIN_SPLIT_CSV,
    VAL_RATIO,
    VAL_SPLIT_CSV,
    ensure_directories,
)


def main() -> None:
    ensure_directories()
    if not METADATA_CSV.exists():
        print(f"[ERROR] Metadata file not found: {METADATA_CSV}")
        print("Run `python scripts/prepare_dataset.py` first.")
        sys.exit(1)

    df = pd.read_csv(METADATA_CSV)
    if len(df) < 10:
        print("[ERROR] Not enough images to split.")
        sys.exit(1)

    # Stratified 70% train / 30% temp (15% val + 15% test)
    strat_col = df["label"].astype(str) + "_" + df["surface_type"].astype(str)
    if strat_col.value_counts().min() < 3:
        strat_col = df["label"]

    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=strat_col,
        random_state=RANDOM_SEED,
    )

    temp_strat = temp_df["label"].astype(str) + "_" + temp_df["surface_type"].astype(str)
    if temp_strat.value_counts().min() < 2:
        temp_strat = temp_df["label"]

    relative_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_strat,
        random_state=RANDOM_SEED,
    )

    train_df.to_csv(TRAIN_SPLIT_CSV, index=False)
    val_df.to_csv(VAL_SPLIT_CSV, index=False)
    test_df.to_csv(TEST_SPLIT_CSV, index=False)

    print(f"[Split] Train ({TRAIN_RATIO*100:.0f}%): {len(train_df)} -> {TRAIN_SPLIT_CSV}")
    print(f"        Crack ratio: {train_df['label'].mean():.4f}")
    print(f"[Split] Val   ({VAL_RATIO*100:.0f}%): {len(val_df)} -> {VAL_SPLIT_CSV}")
    print(f"        Crack ratio: {val_df['label'].mean():.4f}")
    print(f"[Split] Test  ({TEST_RATIO*100:.0f}%): {len(test_df)} -> {TEST_SPLIT_CSV}")
    print(f"        Crack ratio: {test_df['label'].mean():.4f}")


if __name__ == "__main__":
    main()
