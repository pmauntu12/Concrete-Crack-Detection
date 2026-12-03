from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
from sklearn.metrics import f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import RANDOM_SEED, SVM_PARAM_GRID


class CrackSVMClassifier:
    """StandardScaler + class-weighted RBF SVM with validation hyperparameter tuning."""

    def __init__(self, c_value: float = 1.0, gamma: Any = "scale"):
        self.scaler = StandardScaler()
        self.svm = SVC(
            C=c_value,
            gamma=gamma,
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_SEED,
        )
        self.best_params: Dict[str, Any] = {"C": c_value, "gamma": gamma}
        self.is_fitted = False

    def fit_with_validation(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        param_grid: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Any], float]:
        """
        Fit StandardScaler strictly on X_train, transform X_val, and tune C/gamma
        on the validation set optimizing Crack-class F1 score (with recall tiebreak).
        """
        grid = param_grid or SVM_PARAM_GRID

        # Fit scaler ONLY on training data to avoid data leakage
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        best_score = -1.0
        best_recall = -1.0
        best_model = None
        best_cfg: Dict[str, Any] = grid[0]

        for cfg in grid:
            candidate = SVC(
                C=cfg["C"],
                gamma=cfg["gamma"],
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=RANDOM_SEED,
            )
            candidate.fit(X_train_scaled, y_train)
            val_preds = candidate.predict(X_val_scaled)
            val_f1 = float(f1_score(y_val, val_preds, pos_label=1, zero_division=0))
            val_rec = float(recall_score(y_val, val_preds, pos_label=1, zero_division=0))

            if (val_f1 > best_score) or (np.isclose(val_f1, best_score) and val_rec > best_recall):
                best_score = val_f1
                best_recall = val_rec
                best_model = candidate
                best_cfg = cfg

        assert best_model is not None
        self.svm = best_model
        self.best_params = dict(best_cfg)
        self.is_fitted = True
        return self.best_params, best_score

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.svm.predict(X_scaled)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.svm.predict_proba(X_scaled)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "svm": self.svm,
                "best_params": self.best_params,
            },
            str(path),
        )

    @classmethod
    def load(cls, path: Path) -> "CrackSVMClassifier":
        payload = joblib.load(str(path))
        obj = cls()
        obj.scaler = payload["scaler"]
        obj.svm = payload["svm"]
        obj.best_params = payload.get("best_params", {})
        obj.is_fitted = True
        return obj
