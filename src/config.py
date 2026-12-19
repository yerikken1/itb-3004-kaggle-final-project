"""Project-wide paths, seed and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
FIGURES_DIR = ROOT / "reports" / "figures"
TABLES_DIR = ROOT / "reports" / "tables"

RANDOM_STATE = 42
TARGET = "Attrition"
# Constant columns carry no information; EmployeeNumber is a row identifier.
CONSTANT_COLS = ["EmployeeCount", "Over18", "StandardHours"]
ID_COLS = ["EmployeeNumber"]
TEST_SIZE = 0.2
N_SPLITS = 5
