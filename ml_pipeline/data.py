import hashlib
import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from ml_pipeline.cleaning import apply_cleaning, load_raw_dataframe

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
CONFIGS_DIR = BASE_DIR / "configs"
DATASETS_DIR = CONFIGS_DIR / "datasets"
MODELS_DIR = CONFIGS_DIR / "models"
DEFAULT_DATASET = "porto"
CONFIG_PATH = DATASETS_DIR / DEFAULT_DATASET / "pipeline_config.json"
IMPUTER_CONFIG_PATH = DATASETS_DIR / DEFAULT_DATASET / "imputer_config.json"


def list_datasets():
    """Return the dataset names that have a config folder."""
    if not DATASETS_DIR.is_dir():
        return []
    return sorted(
        folder.name
        for folder in DATASETS_DIR.iterdir()
        if (folder / "pipeline_config.json").is_file()
        and (folder / "imputer_config.json").is_file()
    )


def dataset_paths(dataset=DEFAULT_DATASET):
    """Return the pipeline and imputer config paths for one dataset."""
    folder = DATASETS_DIR / dataset
    pipeline_path = folder / "pipeline_config.json"
    imputer_path = folder / "imputer_config.json"
    if not pipeline_path.is_file() or not imputer_path.is_file():
        available = list_datasets()
        options = ", ".join(available) if available else "none"
        raise ValueError(
            f"Unknown dataset '{dataset}'. Available datasets: {options}."
        )
    return pipeline_path, imputer_path


def dataset_model_config_paths(dataset=DEFAULT_DATASET):
    """Return shared model configs with any dataset override of the same name."""
    configs = {}
    if MODELS_DIR.is_dir():
        for path in sorted(MODELS_DIR.glob("*_config.json")):
            configs[path.name] = path
    overrides_dir = DATASETS_DIR / dataset / "models"
    if overrides_dir.is_dir():
        for path in sorted(overrides_dir.glob("*_config.json")):
            configs[path.name] = path
    return [configs[name] for name in sorted(configs)]


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_imputer_config(path=IMPUTER_CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_dataset(config):
    """Load, merge, clean, save the cleaned data, and return X and y."""
    df = load_raw_dataframe(config)
    df = apply_cleaning(df, config)

    limit = config.get("price_limit")
    if limit is not None:
        df = df[df[config["target"]] <= limit]

    df = df.dropna(subset=[config["target"]])

    cleaned_path = config.get("cleaned_data_path")
    if cleaned_path:
        path = PROJECT_ROOT / cleaned_path
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"Saved cleaned data: {cleaned_path} ({len(df):,} rows)")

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


def _file_info(path):
    try:
        stat = path.stat()
        return {"size": stat.st_size, "mtime": stat.st_mtime}
    except OSError:
        return None


def split_signature(config):
    """Hash of everything that affects the row set or the split."""
    data_path = config["data_path"]
    files = {"data_path": _file_info(PROJECT_ROOT / data_path)}
    merge = config.get("merge")
    if merge:
        files["merge_path"] = _file_info(PROJECT_ROOT / merge["path"])
    payload = {
        "data_path": data_path,
        "merge": merge,
        "drop_columns": config.get("drop_columns", []),
        "cleaning": config.get("cleaning"),
        "price_limit": config.get("price_limit"),
        "sample_rows": config.get("sample_rows"),
        "random_state": config.get("random_state", 42),
        "test_size": config.get("test_size"),
        "validation_size": config.get("validation_size"),
        "files": files,
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_path(config):
    rel = config.get("split_file", "ml_pipeline/splits/split.json")
    return PROJECT_ROOT / rel


def _valid_split(saved, n):
    if not isinstance(saved, dict):
        return False
    train, val, test = saved.get("train"), saved.get("val"), saved.get("test")
    if not (isinstance(train, list) and isinstance(val, list) and isinstance(test, list)):
        return False
    if len(train) + len(val) + len(test) != n:
        return False
    all_idx = train + val + test
    if len(set(all_idx)) != len(all_idx):
        return False
    if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= n for i in all_idx):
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
    train_idx = X.index.get_indexer(X_train.index).tolist()
    val_idx = X.index.get_indexer(X_val.index).tolist()
    test_idx = X.index.get_indexer(X_test.index).tolist()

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
