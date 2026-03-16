from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLE_DIR = DATA_DIR / "sample"

REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BERT_DIR = ARTIFACTS_DIR / "bert" / "best"

TEXT_COL = "text"
LABEL_COL = "label"

RANDOM_STATE = 42
MAX_LENGTH = 128
MODEL_NAME = "bert-base-chinese"

THUCNEWS_LABELS = [
    "体育", "财经", "房产", "家居", "教育",
    "科技", "时尚", "时政", "游戏", "娱乐"
]