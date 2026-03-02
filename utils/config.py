import os
import random
import numpy as np
from datetime import datetime

# =====================================================
# PATH CONFIGURATION
# =====================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

for d in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# =====================================================
# GLOBAL CONSTANTS
# =====================================================
RANDOM_SEED = 42
MIN_ROWS_REQUIRED = 20
MAX_MISSING_RATIO = 0.6

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# =====================================================
# LABEL STANDARDIZATION (CRITICAL FIX)
# =====================================================
# Covers UCI, Kaggle, clinical, and real-world autism datasets
POSSIBLE_LABEL_COLUMNS = [
    # Common ASD labels
    "class/asd",
    "class_asd",
    "class",
    "asd",
    "autism",
    "autism_spectrum",

    # Dataset-specific labels
    "austim",     # typo exists in real datasets
    "result",

    # Generic ML labels
    "diagnosis",
    "label",
    "target"
]

# =====================================================
# SEED CONTROL
# =====================================================
def set_global_seed(seed=RANDOM_SEED):
    """
    Sets global random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)