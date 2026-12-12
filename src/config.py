"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"

for _p in (DATA_PROCESSED, MODELS_DIR, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "TARGET"
ID_COL = "SK_ID_CURR"

# Shapes promised in the project brief (Dataset Files & Scale table)
EXPECTED_SHAPES = {
    "application_train.csv": (307_511, 122),
    "application_test.csv": (48_744, 121),
}

# Split proportions: 70 % train / 15 % validation / 15 % test (stratified)
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Columns whose missing share (measured on the TRAIN split only) exceeds this are dropped,
# unless they are whitelisted as strong / structural signals.
DROP_MISSING_THRESHOLD = 0.60
KEEP_DESPITE_MISSING = ["EXT_SOURCE_1", "OWN_CAR_AGE"]

DAYS_EMPLOYED_SENTINEL = 365_243

# Categorical columns with many levels -> in-fold target encoding
HIGH_CARDINALITY = ["ORGANIZATION_TYPE", "OCCUPATION_TYPE"]
HIGH_CARD_THRESHOLD = 15

# Monetary columns with heavy right tails
SKEWED_AMOUNTS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
