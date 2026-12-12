"""Central paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
RES = ROOT / "results"
CACHE = ROOT / ".cache"
for p in (DATA_PROC, FIG, TAB, RES, CACHE):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "TARGET"
ID = "SK_ID_CURR"
SPLIT = (0.70, 0.15, 0.15)           # train / validation / test
DROP_MISSING_THRESHOLD = 0.60        # drop non-structural columns with > 60% nulls
PROTECTED_COLS = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")  # strong signal: keep + flag
HIGH_CARD_COLS = ["ORGANIZATION_TYPE", "OCCUPATION_TYPE"]
LOG_COLS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
