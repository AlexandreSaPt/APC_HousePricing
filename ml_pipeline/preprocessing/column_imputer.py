from sklearn.base import BaseEstimator, TransformerMixin

from ml_pipeline.imputers import create_imputer


class ColumnImputer(BaseEstimator, TransformerMixin):
    """Apply one named imputation strategy to one column.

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
        X = X.copy()
        X[self.column] = self.imputer_.transform(X)
        return X
