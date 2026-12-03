import sys
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import (
    FEATURES_DIR,
    SVM_CNN_PATH,
    SVM_DIP_PATH,
    SVM_FUSION_PATH,
    ensure_directories,
)
from src.classification.svm_classifier import CrackSVMClassifier


def main() -> None:
    ensure_directories()

    y_train = np.load(FEATURES_DIR / "y_train.npy")
    y_val = np.load(FEATURES_DIR / "y_val.npy")

    dip_train = np.load(FEATURES_DIR / "dip_train.npy")
    dip_val = np.load(FEATURES_DIR / "dip_val.npy")

    # Experiment 1: DIP features only + RBF SVM
    print("\n[Experiment 1] Training Model 1: DIP Features + RBF SVM ...")
    svm_dip = CrackSVMClassifier()
    best_cfg_1, val_f1_1 = svm_dip.fit_with_validation(dip_train, y_train, dip_val, y_val)
    svm_dip.save(SVM_DIP_PATH)
    print(f"  Best params: {best_cfg_1} | Val Crack F1: {val_f1_1:.4f} | Saved -> {SVM_DIP_PATH}")

    cnn_train_path = FEATURES_DIR / "cnn_train.npy"
    cnn_val_path = FEATURES_DIR / "cnn_val.npy"
    if not cnn_train_path.exists() or not cnn_val_path.exists():
        print("\n[Warning] CNN features not found; skipping Model 2 and Model 3.")
        return

    cnn_train = np.load(cnn_train_path)
    cnn_val = np.load(cnn_val_path)

    # Experiment 2: ResNet18 features only + RBF SVM
    print("\n[Experiment 2] Training Model 2: ResNet18 Features + RBF SVM ...")
    svm_cnn = CrackSVMClassifier()
    best_cfg_2, val_f1_2 = svm_cnn.fit_with_validation(cnn_train, y_train, cnn_val, y_val)
    svm_cnn.save(SVM_CNN_PATH)
    print(f"  Best params: {best_cfg_2} | Val Crack F1: {val_f1_2:.4f} | Saved -> {SVM_CNN_PATH}")

    # Experiment 3: Hybrid Fusion (DIP + ResNet18) + RBF SVM
    print("\n[Experiment 3] Training Model 3: DIP + ResNet18 Fusion + RBF SVM ...")
    fusion_train = np.hstack([dip_train, cnn_train])
    fusion_val = np.hstack([dip_val, cnn_val])
    svm_fusion = CrackSVMClassifier()
    best_cfg_3, val_f1_3 = svm_fusion.fit_with_validation(fusion_train, y_train, fusion_val, y_val)
    svm_fusion.save(SVM_FUSION_PATH)
    print(f"  Best params: {best_cfg_3} | Val Crack F1: {val_f1_3:.4f} | Saved -> {SVM_FUSION_PATH}")


if __name__ == "__main__":
    main()
