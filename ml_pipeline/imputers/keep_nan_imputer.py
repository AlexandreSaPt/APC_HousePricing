from ml_pipeline.imputers.base_imputer import BaseImputer


class KeepNanImputer(BaseImputer):
    """Leave missing values in place. Nothing is imputed."""

    name = "keep_nan"
    fills_missing = False

    def fit(self, df, column):
        self.column_ = column
        return self

    def transform(self, df):
        return df[self.column_].copy()
