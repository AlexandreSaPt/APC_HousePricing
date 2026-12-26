from ml_pipeline.imputers.base_imputer import BaseImputer


class MedianImputer(BaseImputer):
    """Fill missing values with the median learned from the training data."""

    name = "median"

    def fit(self, df, column):
        self.column_ = column
        self.value_ = df[column].median()
        return self

    def transform(self, df):
        return df[self.column_].fillna(self.value_)
