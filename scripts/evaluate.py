import sys
from pathlib import Path
from typing import Dict, List
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import (
    FEATURES_DIR,
    GRAPHS_DIR,
    REPORTS_DIR,
    SVM_CNN_PATH,
    SVM_DIP_PATH,
    SVM_FUSION_PATH,
    ensure_directories,
)
from src.classification.svm_classifier import CrackSVMClassifier
from src.evaluation.evaluate_model import evaluate_predictions, save_all_evaluation_artifacts


def main() -> None:
    ensure_directories()

    y_test = np.load(FEATURES_DIR / "y_test.npy")
    dip_test = np.load(FEATURES_DIR / "dip_test.npy")

    results: List[Dict[str, object]] = []

    if SVM_DIP_PATH.exists():
        clf1 = CrackSVMClassifier.load(SVM_DIP_PATH)
        pred1 = clf1.predict(dip_test)
        prob1 = clf1.predict_proba(dip_test)[:, 1]
        results.append(evaluate_predictions("Model 1 (DIP + SVM)", y_test, pred1, prob1))

    cnn_test_path = FEATURES_DIR / "cnn_test.npy"
    if cnn_test_path.exists() and SVM_CNN_PATH.exists():
        cnn_test = np.load(cnn_test_path)
        clf2 = CrackSVMClassifier.load(SVM_CNN_PATH)
        pred2 = clf2.predict(cnn_test)
        prob2 = clf2.predict_proba(cnn_test)[:, 1]
        results.append(evaluate_predictions("Model 2 (ResNet18 + SVM)", y_test, pred2, prob2))

        if SVM_FUSION_PATH.exists():
            fusion_test = np.hstack([dip_test, cnn_test])
            clf3 = CrackSVMClassifier.load(SVM_FUSION_PATH)
            pred3 = clf3.predict(fusion_test)
            prob3 = clf3.predict_proba(fusion_test)[:, 1]
            results.append(evaluate_predictions("Model 3 (DIP + ResNet18 + SVM)", y_test, pred3, prob3))

    if not results:
        print("[ERROR] No trained classifiers found. Run `python scripts/train_classifier.py` first.")
        sys.exit(1)

    summary_df = save_all_evaluation_artifacts(results)
    print("\n================ TEST SET EVALUATION ================")
    print(summary_df.to_string(index=False))
    print("=====================================================")
    print(f"Graphs saved to : {GRAPHS_DIR}")
    print(f"Reports saved to: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
