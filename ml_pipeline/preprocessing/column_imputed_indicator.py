from sklearn.base import BaseEstimator, TransformerMixin

from ml_pipeline.imputers import create_imputer


class ColumnImputedIndicator(BaseEstimator, TransformerMixin):
    """Add a 0/1 column: 1 where the imputer filled a missing value.

    The imputer is fitted on the training data only, inside the pipeline.
    """

    def __init__(self, column, imputer_name):
        self.column = column
        self.imputer_name = imputer_name

    def fit(self, X, y=None):
        self.imputer_ = create_imputer(self.imputer_name)
        self.imputer_.fit(X, self.column)
        return self

    def transform(self, X):
        mask = self.imputer_.imputed_mask(X)
        return mask.to_numpy(dtype=int).reshape(-1, 1)
