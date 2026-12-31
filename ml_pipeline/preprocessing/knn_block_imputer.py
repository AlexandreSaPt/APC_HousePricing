import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer


class KnnBlockImputer(BaseEstimator, TransformerMixin):
    """Impute several numeric columns together with k-nearest neighbours.

    The neighbour distances use scaled numeric feature columns. Scaling is
    fitted on the training data only and ignores NaN values. The KNN imputer
    is also fitted on the training data only, so validation and test rows use
    training rows as donors. A "<column>_imputed" marker is added only for
    target columns listed in marker_columns, before the values are replaced.
    When marker_columns is None, every target column gets a marker.
    """

    marker_columns = None

    def __init__(
        self,
        target_columns=None,
        feature_columns=None,
        n_neighbors=5,
        weights="uniform",
        marker_columns=None,
    ):
        self.target_columns = target_columns
        self.feature_columns = feature_columns
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.marker_columns = marker_columns

    def fit(self, X, y=None):
        targets = list(dict.fromkeys(self.target_columns or []))
        features = list(dict.fromkeys(self.feature_columns or []))
        if not targets:
            raise ValueError("KNN imputer needs at least one target column.")
        if not features:
            raise ValueError("KNN imputer needs at least one feature column.")

        missing_features = [col for col in features if col not in X.columns]
        missing_targets = [col for col in targets if col not in X.columns]
        if missing_features:
            raise ValueError(
                "KNN feature column(s) not in the data: "
                + ", ".join(missing_features)
                + "."
            )
        if missing_targets:
            raise ValueError(
                "KNN target column(s) not in the data: "
                + ", ".join(missing_targets)
                + "."
            )

        features = list(dict.fromkeys(features + targets))
        feature_df = X[features]
        means = feature_df.mean(axis=0, skipna=True).fillna(0.0)
        scales = feature_df.std(axis=0, skipna=True, ddof=0).fillna(1.0)
        scales = scales.replace(0.0, 1.0)

        self.target_columns_ = targets
        if self.marker_columns is None:
            markers = list(targets)
        else:
            marker_set = set(self.marker_columns)
            markers = [col for col in targets if col in marker_set]
        self.marker_columns_ = markers
        self.feature_columns_ = features
        self.means_ = means.to_numpy(dtype=float)
        self.scales_ = scales.to_numpy(dtype=float)
        self.imputer_ = KNNImputer(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            keep_empty_features=True,
        )
        self.imputer_.fit(self._scale(feature_df))
        return self

    def _scale(self, frame):
        values = frame.to_numpy(dtype=float, copy=True)
        return (values - self.means_) / self.scales_

    def transform(self, X):
        X = X.copy()
        # Old saved models have no marker_columns_. They marked all targets.
        marker_columns = getattr(self, "marker_columns_", self.target_columns_)
        for col in marker_columns:
            X[f"{col}_imputed"] = X[col].isna().to_numpy(dtype=int)

        feature_values = self._scale(X[self.feature_columns_])
        imputed_values = self.imputer_.transform(feature_values)
        positions = [
            self.feature_columns_.index(col) for col in self.target_columns_
        ]
        for col, position in zip(self.target_columns_, positions):
            values = (
                imputed_values[:, position] * self.scales_[position]
                + self.means_[position]
            )
            X[col] = values
        return X
