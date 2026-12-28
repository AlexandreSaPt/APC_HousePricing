import hashlib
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


def split_signature(config):
    """Hash of everything that affects the row set or the split."""
    data_path = config["data_path"]
    csv_path = PROJECT_ROOT / data_path
    try:
        stat = csv_path.stat()
        file_info = {"size": stat.st_size, "mtime": stat.st_mtime}
    except OSError:
        file_info = None
    payload = {
        "data_path": data_path,
        "drop_columns": config.get("drop_columns", []),
        "cleaning": config.get("cleaning"),
        "price_limit": config.get("price_limit"),
        "sample_rows": config.get("sample_rows"),
        "random_state": config.get("random_state", 42),
        "test_size": config.get("test_size"),
        "validation_size": config.get("validation_size"),
        "file": file_info,
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_path(config):
    rel = config.get("split_file", "ml_pipeline/splits/split.json")
    return PROJECT_ROOT / rel


def _valid_split(saved, n):
    if not isinstance(saved, dict):
        return False
    train = saved.get("train")
    val = saved.get("val")
    test = saved.get("test")
    if not (isinstance(train, list) and isinstance(val, list) and isinstance(test, list)):
        return False
    if len(train) + len(val) + len(test) != n:
        return False
    if len(set(train)) != len(train) or len(set(val)) != len(val) or len(set(test)) != len(test):
        return False
    if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
        return False
    if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= n for i in train + val + test):
        return False
    return True


def load_or_create_split(X, y, config):
    """Reuse a saved split when the config and data are unchanged; else create and save one."""
    sig = split_signature(config)
    path = _split_path(config)
    n = len(X)

    if path.exists():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved = None
        if (
            isinstance(saved, dict)
            and saved.get("signature") == sig
            and _valid_split(saved, n)
        ):
            train_idx = saved["train"]
            val_idx = saved["val"]
            test_idx = saved["test"]
            print(f"Reusing saved split ({path})")
            return (
                X.iloc[train_idx],
                X.iloc[val_idx],
                X.iloc[test_idx],
                y.iloc[train_idx],
                y.iloc[val_idx],
                y.iloc[test_idx],
            )

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, config)
    pos = {label: i for i, label in enumerate(X.index)}
    train_idx = [pos[label] for label in X_train.index]
    val_idx = [pos[label] for label in X_val.index]
    test_idx = [pos[label] for label in X_test.index]

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"signature": sig, "train": train_idx, "val": val_idx, "test": test_idx},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Created split ({path})")
    return X_train, X_val, X_test, y_train, y_val, y_test