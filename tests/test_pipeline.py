import sys
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.classification.svm_classifier import CrackSVMClassifier
from src.feature_extraction.dip_features import extract_dip_features, get_dip_feature_names
from src.preprocessing.image_preprocessing import run_dip_pipeline


def _make_sample_image(cracked: bool) -> np.ndarray:
    img = np.full((256, 256, 3), 150, dtype=np.uint8)
    if cracked:
        img[120:125, 20:230, :] = 20
    return img


def test_dip_pipeline_keys_and_shapes():
    rgb = _make_sample_image(cracked=True)
    stages = run_dip_pipeline(rgb)
    for key in ("rgb", "gray", "clahe", "blurred", "sobel", "canny", "otsu_binary", "blackhat", "morph_closed"):
        assert key in stages
        assert stages[key].shape[:2] == (256, 256)


def test_dip_feature_vector_matches_names():
    rgb = _make_sample_image(cracked=True)
    vec = extract_dip_features(rgb)
    names = get_dip_feature_names()
    assert vec.ndim == 1
    assert len(vec) == len(names)
    assert np.all(np.isfinite(vec))


def test_svm_classifier_fit_and_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    X_train = np.vstack([rng.normal(-2.0, 0.5, (20, 10)), rng.normal(2.0, 0.5, (20, 10))])
    y_train = np.array([0] * 20 + [1] * 20)
    X_val = np.vstack([rng.normal(-2.0, 0.5, (8, 10)), rng.normal(2.0, 0.5, (8, 10))])
    y_val = np.array([0] * 8 + [1] * 8)

    clf = CrackSVMClassifier()
    _, val_f1 = clf.fit_with_validation(X_train, y_train, X_val, y_val, param_grid=[{"C": 1.0, "gamma": "scale"}])
    assert val_f1 > 0.8

    model_file = tmp_path / "test_svm.joblib"
    clf.save(model_file)
    loaded = CrackSVMClassifier.load(model_file)
    preds = loaded.predict(X_val)
    assert preds.shape == y_val.shape
