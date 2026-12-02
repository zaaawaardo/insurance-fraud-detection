from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN = PROJECT_ROOT / "data/raw/text_reports/train_claims.csv"
DEFAULT_TEST = PROJECT_ROOT / "data/raw/text_reports/test_claims.csv"
DEFAULT_OUT = PROJECT_ROOT / "data/processed/text/claims_clean.csv"
DEFAULT_UNLABELED = PROJECT_ROOT / "data/processed/text/claims_unlabeled.csv"
ID_COLUMN = "ClaimID"

LABEL_MAP = {
    "1": 1, "true": 1, "yes": 1, "y": 1, "fraud": 1, "fraudulent": 1,
    "0": 0, "false": 0, "no": 0, "n": 0,
    "not fraud": 0, "non-fraud": 0, "non fraud": 0, "legitimate": 0, "legit": 0,
}

def normalize_fraud_label(series: pd.Series) -> pd.Series:

    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int).clip(0, 1)
    cleaned = series.astype(str).str.strip().str.lower()
    mapped = cleaned.map(LABEL_MAP)
    if mapped.isna().any():
        unknown = cleaned[mapped.isna()].unique().tolist()
        raise ValueError(f"Unrecognized FraudLabel values: {unknown}")
    return mapped.astype(int)

def clean_text(text) -> str:

    text = str(text).lower()
    text = re.sub(r"http\S+|\S+@\S+|<[^>]+>", " ", text)
    text = re.sub(r"\d+", " num ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def load_source(path: Path) -> pd.DataFrame:

    df = pd.read_csv(path)
    missing = {"Description", "FraudLabel"} - set(df.columns)
    if missing:
        raise KeyError(f"{path} is missing columns {sorted(missing)}. Found: {df.columns.tolist()}")
    df = df.dropna(subset=["Description", "FraudLabel"])
    out = pd.DataFrame({
        "ClaimID": df[ID_COLUMN].astype(str).values if ID_COLUMN in df.columns else None,
        "Description": df["Description"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip(),
        "FraudLabel": normalize_fraud_label(df["FraudLabel"]),
    })
    return out[out["Description"] != ""]

def _clean_and_filter(df: pd.DataFrame, min_words: int, dedupe: bool = True):

    df = df.copy()
    df["text"] = df["Description"].apply(clean_text)
    n_start = len(df)

    df = df[df["text"].str.split().str.len() >= min_words]
    n_short = n_start - len(df)

    n_conflict = 0
    n_dup = 0
    if dedupe:
        n_labels = df.groupby("text")["FraudLabel"].transform("nunique")
        n_conflict = int((n_labels > 1).sum())
        df = df[n_labels == 1]
        n_before = len(df)
        df = df.drop_duplicates(subset="text")
        n_dup = n_before - len(df)
    return df.reset_index(drop=True), {"start": n_start, "short": n_short,
                                       "conflict": n_conflict, "duplicate": n_dup}

def build_clean_dataset(
    train_path: Path = DEFAULT_TRAIN,
    test_path: Path = DEFAULT_TEST,
    out_path: Path = DEFAULT_OUT,
    unlabeled_path: Path = DEFAULT_UNLABELED,
    min_words: int = 5,
    test_size: float = 0.1,
    seed: int = 42,
    use_test_labels: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:

    sources = {"train": load_source(Path(train_path)), "test": load_source(Path(test_path))}

    labeled, unlabeled = [], []
    for name, d in sources.items():
        if not use_test_labels and d["FraudLabel"].nunique() < 2 and len(d) > 50:
            unlabeled.append(d.assign(source=name))
            if verbose:
                print(f"{name}: single FraudLabel value "
                      f"({int(d['FraudLabel'].iloc[0])}) in {len(d)} rows -> "
                      f"unlabeled")
        else:
            labeled.append(d.assign(source=name))
    if not labeled:
        raise ValueError("No labelled data left: every source file has a single FraudLabel value.")

    df, stats = _clean_and_filter(pd.concat(labeled, ignore_index=True), min_words, dedupe=True)
    df.insert(0, "row_id", range(len(df)))

    _, idx_test = train_test_split(df.index, test_size=test_size,
                                   stratify=df["FraudLabel"], random_state=seed)
    df["split"] = "train"
    df.loc[idx_test, "split"] = "test"

    cols = ["row_id", "ClaimID", "Description", "FraudLabel", "text", "split"]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(out_path, index=False, encoding="utf-8")

    n_unl = 0
    if unlabeled:
        unl, _ = _clean_and_filter(pd.concat(unlabeled, ignore_index=True), min_words, dedupe=False)
        unl = unl.drop(columns=["FraudLabel"])
        Path(unlabeled_path).parent.mkdir(parents=True, exist_ok=True)
        unl[["ClaimID", "Description", "text", "source"]].to_csv(unlabeled_path, index=False, encoding="utf-8")
        n_unl = len(unl)

    if verbose:
        print(f"Labelled rows loaded: {stats['start']}")
        print(f"  under {min_words} words: {stats['short']}")
        print(f"  conflicting labels: {stats['conflict']}")
        print(f"  duplicates: {stats['duplicate']}")
        print(f"Labelled rows saved to {out_path}: {len(df)}")
        print(df.groupby("split")["FraudLabel"].agg(rows="count", fraud=lambda x: int(x.sum()),
                                                    fraud_rate="mean").round(4))
        if n_unl:
            print(f"Unlabeled rows saved to {unlabeled_path}: {n_unl}")
        n_fraud = int(df["FraudLabel"].sum())
        if len(df) < 500:
            print(f"Labelled rows: {len(df)}")
        if n_fraud < 100:
            print(f"Fraud examples: {n_fraud}")
        if df["FraudLabel"].mean() < 0.10:
            print("Strong class imbalance.")
    return df

def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and split the claim-description dataset.")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--use-test-labels", action="store_true",
                        help="trust the labels of a single-class file instead of treating it as unlabeled")
    args = parser.parse_args()
    build_clean_dataset(args.train, args.test, args.out, min_words=args.min_words,
                        use_test_labels=args.use_test_labels)

if __name__ == "__main__":
    main()
