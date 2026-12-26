from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_pipeline.imputers import create_imputer
from ml_pipeline.preprocessing.column_imputer import ColumnImputer
from ml_pipeline.preprocessing.column_imputed_indicator import (
    ColumnImputedIndicator,
)


def build_preprocessor(columns, config, imputers):
    """Build a fresh, unfitted preprocessor for the given feature columns.

    imputers maps a column name to its strategy name, for example
    {"lote_size_m2": "median", "construction_year": "keep_nan"}.
    """
    num_cols = config["num_cols"]
    cat_cols = config["cat_cols"]
    bin_cols = [c for c in columns if c not in num_cols and c not in cat_cols]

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
    transformers.append(("bin", "passthrough", bin_cols))
    transformers.append(
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
    )
    return ColumnTransformer(transformers)
