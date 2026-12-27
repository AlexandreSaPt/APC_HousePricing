import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CONFIG_PATH = BASE_DIR / "configs" / "pipeline_config.json"
IMPUTER_CONFIG_PATH = BASE_DIR / "configs" / "imputer_config.json"


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_imputer_config(path=IMPUTER_CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _apply_cleaning(df, config):
    """Apply the optional data cleaning rules from the pipeline config."""
    cleaning = config.get("cleaning")
    if not cleaning:
        return df
    target = config["target"]

    for col, max_value in cleaning.get("max_values", {}).items():
        if col in df.columns:
            df = df[df[col].isna() | (df[col] <= max_value)]

    price_area = cleaning.get("price_per_area")
    if price_area and price_area["area_column"] in df.columns:
        area = df[price_area["area_column"]]
        ratio = df[target] / area
        keep = area.isna() | (
            (ratio >= price_area["min"]) & (ratio <= price_area["max"])
        )
        df = df[keep]

    if cleaning.get("drop_exact_duplicates"):
        df = df.drop_duplicates()

    for rule in cleaning.get("to_nan", []):
        col = rule["column"]
        if col not in df.columns:
            continue
        mask = pd.Series(False, index=df.index)
        if "min" in rule:
            mask |= df[col] < rule["min"]
        if "max" in rule:
            mask |= df[col] > rule["max"]
        if "less_than_column" in rule:
            mask |= df[col] < df[rule["less_than_column"]]
        if mask.any():
            df = df.copy()
            df[col] = df[col].astype(float)
            df.loc[df[col].notna() & mask, col] = float("nan")

    if cleaning.get("median_price_for_feature_duplicates"):
        feature_cols = [c for c in df.columns if c != target]
        df = df.groupby(feature_cols, dropna=False, as_index=False, sort=False)[
            target
        ].median()

    return df.reset_index(drop=True)


def load_dataset(config):
    """Load the CSV, apply shared filters, and return X and y."""
    df = pd.read_csv(PROJECT_ROOT / config["data_path"])

    drop_cols = [c for c in config.get("drop_columns", []) if c in df.columns]
    df = df.drop(columns=drop_cols)

    df = _apply_cleaning(df, config)

    limit = config.get("price_limit")
    if limit is not None:
        df = df[df[config["target"]] <= limit]

    df = df.dropna(subset=[config["target"]])

    sample_rows = config.get("sample_rows")
    if sample_rows is not None and len(df) > sample_rows:
        df = df.sample(n=sample_rows, random_state=config.get("random_state", 42))

    X = df.drop(columns=[config["target"]])
    y = df[config["target"]]
    return X, y


def split_data(X, y, config):
    """Split into train, validation, and test sets."""
    val_size = config["validation_size"]
    test_size = config["test_size"]
    X_train, X_rest, y_train, y_rest = train_test_split(
        X,
        y,
        test_size=val_size + test_size,
        random_state=config["random_state"],
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest,
        y_rest,
        test_size=test_size / (val_size + test_size),
        random_state=config["random_state"],
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
