from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_PATH = PROJECT_ROOT / "data/processed/text/claims_clean.csv"
UNLABELED_PATH = PROJECT_ROOT / "data/processed/text/claims_unlabeled.csv"
OOF_PATH = PROJECT_ROOT / "data/processed/text/text_oof_scores.csv"
UNLABELED_SCORES_PATH = PROJECT_ROOT / "data/processed/text/text_scores_unlabeled.csv"
MODEL_DIR = PROJECT_ROOT / "models/nlp"
FIGURES_DIR = PROJECT_ROOT / "reports/figures/nlp"
RESULTS_DIR = PROJECT_ROOT / "reports/results"

REQUIRED_COLUMNS = {"Description", "FraudLabel", "text", "split"}

def load_processed(path: Path = PROCESSED_PATH) -> pd.DataFrame:

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise KeyError(f"{path} is missing columns {sorted(missing)}")
    if "row_id" not in df.columns:
        df["row_id"] = range(len(df))
    if "ClaimID" not in df.columns:
        df["ClaimID"] = None
    return df

def split_xy(df: pd.DataFrame, column: str = "text"):

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]
    return train[column], train["FraudLabel"], test[column], test["FraudLabel"]
