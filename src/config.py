# src/config.py
# Central configuration file for the project

from pathlib import Path


# Paths


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


# Data
RAW_DATA_FILE = RAW_DATA_DIR / "bank_data.csv"
TARGET_COLUMN = "Class"   # fraud label

# Train / Test

TEST_SIZE = 0.2
RANDOM_STATE = 42
STRATIFY = True

# Modeling

THRESHOLD = 0.5

LOGREG_PARAMS = {
    "max_iter": 1000,
    "n_jobs": -1,
    "random_state": RANDOM_STATE
}


# Evaluation

POSITIVE_CLASS_LABEL = 1
