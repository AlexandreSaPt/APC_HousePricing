from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_pipeline.imputers import create_imputer, is_knn_imputer
from ml_pipeline.preprocessing.column_imputer import ColumnImputer
from ml_pipeline.preprocessing.column_imputed_indicator import (
    ColumnImputedIndicator,
)
from ml_pipeline.preprocessing.derived_columns import DerivedColumns
from ml_pipeline.preprocessing.knn_block_imputer import KnnBlockImputer


def _knn_parameters(knn_cols, imputers, knn_options):
    """Return the shared feature columns, k, and weights for a KNN block."""
    options = knn_options or {}
    specs = [imputers[col] for col in knn_cols]
    configs = [spec if isinstance(spec, dict) else {} for spec in specs]

    neighbors = {
        config.get("n_neighbors", options.get("n_neighbors", 5))
        for config in configs
    }
    weights = {
        config.get("weights", options.get("weights", "uniform"))
        for config in configs
    }
    if len(neighbors) != 1:
        raise ValueError(
            "All KNN columns in one preprocessor must use the same n_neighbors."
        )
    if len(weights) != 1:
        raise ValueError(
            "All KNN columns in one preprocessor must use the same weights."
        )

    return next(iter(neighbors)), next(iter(weights))


def columns_with_nan(X, config):
    """Return feature columns with at least one NaN in the given data.

    Derived columns are built first because a formula can make a NaN value
    even when its input columns have no NaN.
    """
    derived_rules = config.get("derived_columns", [])
    frame = X
    if derived_rules:
        frame = DerivedColumns(derived_rules).fit_transform(X)
    features = set(config.get("num_cols", [])) | set(config.get("cat_cols", []))
    return {
        col
        for col in features
        if col in frame.columns and frame[col].isna().any()
    }


def build_preprocessor(
    columns,
    config,
    imputers,
    binary_imputer=None,
    knn_options=None,
    nan_columns=None,
):
    """Build a fresh, unfitted preprocessor for the given feature columns.

    imputers maps a numeric column name to its strategy, for example
    {"lote_size_m2": "median", "construction_year": "keep_nan"}.
    binary_imputer is the fixed strategy used for binary flag columns.
    knn_options holds shared KNN settings: feature_columns and weights.
    nan_columns is the set of feature columns with at least one NaN in the
    training data. Only those columns get a <column>_imputed marker. When it
    is None, every numeric column is treated as having NaN.
    """
    num_cols = config["num_cols"]
    cat_cols = config["cat_cols"]
    derived_rules = config.get("derived_columns", [])
    bin_cols = [c for c in columns if c not in num_cols and c not in cat_cols]
    if binary_imputer is None:
        binary_imputer = {"name": "constant", "value": 0}
    knn_options = knn_options or {}
    derived_cols = {rule["column"] for rule in derived_rules}
    if nan_columns is None:
        nan_columns = set(num_cols)
    else:
        nan_columns = set(nan_columns)

    # Each derived column must be routed through the normal column handling.
    # A formula must use feature columns only; the target is not in X.
    for rule in derived_rules:
        col = rule["column"]
        if col not in num_cols and col not in cat_cols:
            raise ValueError(
                f"Derived column '{col}' must be listed in num_cols or cat_cols."
            )

    for col in num_cols:
        if col not in imputers:
            raise ValueError(f"No imputer configured for column '{col}'.")

    knn_cols = [col for col in num_cols if is_knn_imputer(imputers[col])]
    knn_step = None
    if knn_cols:
        n_neighbors, weights = _knn_parameters(knn_cols, imputers, knn_options)
        feature_columns = list(
            knn_options.get(
                "feature_columns",
                [col for col in num_cols if col not in derived_cols],
            )
        )
        unknown_features = [
            col
            for col in feature_columns
            if col not in num_cols and col not in cat_cols
        ]
        if unknown_features:
            raise ValueError(
                "KNN feature column(s) not in num_cols or cat_cols: "
                + ", ".join(unknown_features)
                + "."
            )
        knn_marker_columns = [col for col in knn_cols if col in nan_columns]
        knn_step = (
            "knn",
            KnnBlockImputer(
                target_columns=knn_cols,
                feature_columns=feature_columns,
                n_neighbors=n_neighbors,
                weights=weights,
                marker_columns=knn_marker_columns,
            ),
        )

    transformers = []
    for col in num_cols:
        if is_knn_imputer(imputers[col]):
            # The KNN step already filled this column.
            transformers.append((col, StandardScaler(), [col]))
            if col in nan_columns:
                transformers.append(
                    (f"{col}_imputed", "passthrough", [f"{col}_imputed"])
                )
            continue

        transformers.append(
            (
                col,
                Pipeline(
                    [
                        ("impute", ColumnImputer(col, imputers[col])),
                        ("scale", StandardScaler()),
                    ]
                ),
                [col],
            )
        )
        if create_imputer(imputers[col]).fills_missing and col in nan_columns:
            transformers.append(
                (
                    f"{col}_imputed",
                    ColumnImputedIndicator(col, imputers[col]),
                    [col],
                )
            )

    for col in bin_cols:
        transformers.append((col, ColumnImputer(col, binary_imputer), [col]))

    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )
    column_transformer = ColumnTransformer(transformers)

    steps = []
    if derived_rules:
        steps.append(("derive", DerivedColumns(derived_rules)))
    if knn_step is not None:
        steps.append(knn_step)
    if not steps:
        return column_transformer
    steps.append(("columns", column_transformer))
    return Pipeline(steps)
