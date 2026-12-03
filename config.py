from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Dataset directories
DATASET_DIR = BASE_DIR / "dataset"
RAW_DATASET_DIR = DATASET_DIR / "raw" / "SDNET2018"
DEMO_DATASET_DIR = DATASET_DIR / "raw" / "SDNET2018_DEMO"
PROCESSED_DIR = DATASET_DIR / "processed"
FEATURES_DIR = PROCESSED_DIR / "features"
SPLITS_DIR = DATASET_DIR / "splits"

METADATA_CSV = PROCESSED_DIR / "metadata.csv"
TRAIN_SPLIT_CSV = SPLITS_DIR / "train.csv"
VAL_SPLIT_CSV = SPLITS_DIR / "val.csv"
TEST_SPLIT_CSV = SPLITS_DIR / "test.csv"

# Model directories
MODELS_DIR = BASE_DIR / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
CLASSIFIER_DIR = MODELS_DIR / "classifier"

FINETUNED_RESNET_PATH = CHECKPOINTS_DIR / "resnet18_finetuned.pth"
SVM_DIP_PATH = CLASSIFIER_DIR / "svm_dip.joblib"
SVM_CNN_PATH = CLASSIFIER_DIR / "svm_cnn.joblib"
SVM_FUSION_PATH = CLASSIFIER_DIR / "svm_fusion.joblib"

# Output directories
OUTPUTS_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

# SDNET2018 folder mapping: (surface_folder, class_folder) -> (surface_name, label)
SDNET_FOLDER_MAP = {
    ("D", "CD"): ("Deck", 1),
    ("D", "UD"): ("Deck", 0),
    ("P", "PC"): ("Pavement", 1),
    ("P", "PU"): ("Pavement", 0),
    ("W", "WC"): ("Wall", 1),
    ("W", "WU"): ("Wall", 0),
}

CLASS_NAMES = {0: "No Crack", 1: "Crack"}

# Planned subset stages (Crack, No Crack)
DATASET_STAGES = {
    "initial": {"crack": 1000, "no_crack": 2000},
    "development": {"crack": 3000, "no_crack": 6000},
    "final": {"crack": 8484, "no_crack": 16968},
    "all": {"crack": None, "no_crack": None},
}

# Stratified split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Image & CPU-friendly training settings
INPUT_IMAGE_SIZE = (256, 256)
CNN_IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
NUM_WORKERS = 0
DEVICE = "cpu"

# SVM hyperparameter search grid (tuned on validation set)
SVM_PARAM_GRID = [
    {"C": 0.1, "gamma": "scale"},
    {"C": 1.0, "gamma": "scale"},
    {"C": 10.0, "gamma": "scale"},
    {"C": 10.0, "gamma": "auto"},
    {"C": 50.0, "gamma": "scale"},
    {"C": 1.0, "gamma": 0.01},
    {"C": 10.0, "gamma": 0.001},
]


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in [
        RAW_DATASET_DIR,
        PROCESSED_DIR,
        FEATURES_DIR,
        SPLITS_DIR,
        CHECKPOINTS_DIR,
        CLASSIFIER_DIR,
        GRAPHS_DIR,
        REPORTS_DIR,
        PREDICTIONS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
