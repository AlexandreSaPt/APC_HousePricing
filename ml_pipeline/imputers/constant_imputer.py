from ml_pipeline.imputers.base_imputer import BaseImputer


class ConstantImputer(BaseImputer):
    """Fill missing values with a fixed value from the config."""

    name = "constant"

    def __init__(self, value):
        self.value = value
        self.value_ = value

    def fit(self, df, column):
        self.column_ = column
        return self

    def transform(self, df):
        return df[self.column_].fillna(self.value_)
