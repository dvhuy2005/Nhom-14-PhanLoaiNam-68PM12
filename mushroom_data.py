"""Nạp, khám phá và chia dữ liệu UCI Mushroom."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_NAME = "agaricus-lepiota.data"
DATA_URL = "https://archive.ics.uci.edu/static/public/73/mushroom.zip"
FEATURES = (
    "cap-shape", "cap-surface", "cap-color", "bruises", "odor",
    "gill-attachment", "gill-spacing", "gill-size", "gill-color",
    "stalk-shape", "stalk-root", "stalk-surface-above-ring",
    "stalk-surface-below-ring", "stalk-color-above-ring",
    "stalk-color-below-ring", "veil-type", "veil-color", "ring-number",
    "ring-type", "spore-print-color", "population", "habitat",
)
LABELS = {"p": 0, "e": 1}
LABEL_NAMES = {"p": "Nhóm cần tránh theo UCI", "e": "Ăn được theo UCI"}
MISSING = "__missing__"
SEED = 42


def load_dataset(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    raw_path = data_dir / RAW_NAME
    if raw_path.is_file():
        raw = pd.read_csv(raw_path, header=None, dtype=str)
    else:
        with ZipFile(data_dir / "mushroom.zip") as archive:
            with archive.open(RAW_NAME) as rows:
                raw = pd.read_csv(rows, header=None, dtype=str)

    if raw.shape[1] != len(FEATURES) + 1:
        raise ValueError("Số cột không khớp bộ dữ liệu UCI Mushroom.")
    raw.columns = ("class", *FEATURES)
    return raw


def summarize_eda(raw: pd.DataFrame) -> dict:
    normalized = raw.apply(lambda column: column.str.strip())
    features = normalized.drop(columns="class")
    missing = features.isna() | features.eq("?")
    return {
        "rows": len(raw),
        "features": features.shape[1],
        "class_counts": normalized["class"].value_counts().to_dict(),
        "missing_counts": missing.sum().to_dict(),
        "duplicate_rows": int(normalized.duplicated().sum()),
        "duplicate_feature_rows": int(features.duplicated().sum()),
        "cardinalities": features.nunique().to_dict(),
        "odor": pd.crosstab(normalized["odor"], normalized["class"]).to_dict(),
        "cap_shape": pd.crosstab(normalized["cap-shape"], normalized["class"]).to_dict(),
        "root_missing": pd.crosstab(missing["stalk-root"], normalized["class"]).to_dict(),
    }


def clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    clean = raw.apply(lambda column: column.str.strip()).drop_duplicates()
    if not clean["class"].isin(LABELS).all():
        raise ValueError("Có nhãn ngoài hai mã e và p của bộ UCI.")

    y = clean["class"].map(LABELS)
    x = clean.drop(columns="class").replace("?", MISSING).fillna(MISSING)
    if x.duplicated().any():
        raise ValueError("Có vector X lặp cần được xử lý trước khi chia tập.")
    return x, y


def stratified_split(x: pd.DataFrame, y: pd.Series, seed: int = SEED):
    """Giữ nguyên cách chia 80/20 của baseline buổi 4."""
    rng = np.random.default_rng(seed)
    train_rows, test_rows = [], []
    for label in LABELS.values():
        rows = rng.permutation(np.flatnonzero(y.to_numpy() == label))
        n_test = round(0.2 * len(rows))
        train_rows.extend(rows[n_test:])
        test_rows.extend(rows[:n_test])

    train_rows = sorted(train_rows)
    test_rows = sorted(test_rows)
    x_train = x.iloc[train_rows]
    selected = list(x_train.columns[x_train.nunique() > 1])
    return x_train[selected], x.iloc[test_rows][selected], y.iloc[train_rows], y.iloc[test_rows]
