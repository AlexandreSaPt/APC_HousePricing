from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_pipeline.imputers import create_imputer
from ml_pipeline.preprocessing.column_imputer import ColumnImputer
from ml_pipeline.preprocessing.column_imputed_indicator import (
    ColumnImputedIndicator,
)
from ml_pipeline.preprocessing.derived_columns import DerivedColumns


def build_preprocessor(columns, config, imputers, binary_imputer=None):
    """Build a fresh, unfitted preprocessor for the given feature columns.

    imputers maps a numeric column name to its strategy, for example
    {"lote_size_m2": "median", "construction_year": "keep_nan"}.
    binary_imputer is the fixed strategy used for binary flag columns.
    """
    num_cols = config["num_cols"]
    cat_cols = config["cat_cols"]
    derived_rules = config.get("derived_columns", [])
    bin_cols = [c for c in columns if c not in num_cols and c not in cat_cols]
    if binary_imputer is None:
        binary_imputer = {"name": "constant", "value": 0}

    # Each derived column must be routed through the normal column handling.
    # A formula must use feature columns only; the target is not in X.
    for rule in derived_rules:
        col = rule["column"]
        if col not in num_cols and col not in cat_cols:
            raise ValueError(
                f"Derived column '{col}' must be listed in num_cols or cat_cols."
            )

    transformers = []
    for col in num_cols:
        if col not in imputers:
            raise ValueError(f"No imputer configured for column '{col}'.")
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
        if create_imputer(imputers[col]).fills_missing:
            transformers.append(
                (
                    f"{col}_imputed",
                    ColumnImputedIndicator(col, imputers[col]),
                    [col],
                )
            )

    binary_fills_missing = create_imputer(binary_imputer).fills_missing
    for col in bin_cols:
        transformers.append((col, ColumnImputer(col, binary_imputer), [col]))
        if binary_fills_missing:
            transformers.append(
                (
                    f"{col}_imputed",
                    ColumnImputedIndicator(col, binary_imputer),
                    [col],
                )
            )

    transformers.append(
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    )
    column_transformer = ColumnTransformer(transformers)
    if not derived_rules:
        return column_transformer
    return Pipeline(
        [
            ("derive", DerivedColumns(derived_rules)),
            ("columns", column_transformer),
        ]
    )
