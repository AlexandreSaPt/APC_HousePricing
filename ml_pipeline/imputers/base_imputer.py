from abc import ABC, abstractmethod


class BaseImputer(ABC):
    """Blueprint for one imputation strategy for one column."""

    name = "base"
    fills_missing = True

    @abstractmethod
    def fit(self, df, column):
        """Learn from the training data for this column and return self."""

    @abstractmethod
    def transform(self, df):
        """Return the filled column."""

    def imputed_mask(self, df):
        """Return a true/false column: true where a NaN value was filled."""
        return df[self.column_].isna()
