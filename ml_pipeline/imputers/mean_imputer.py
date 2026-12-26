from ml_pipeline.imputers.base_imputer import BaseImputer


class MeanImputer(BaseImputer):
    """Fill missing values with the mean learned from the training data."""

    name = "mean"

    def fit(self, df, column):
        self.column_ = column
        self.value_ = df[column].mean()
        return self

    def transform(self, df):
        return df[self.column_].fillna(self.value_)
