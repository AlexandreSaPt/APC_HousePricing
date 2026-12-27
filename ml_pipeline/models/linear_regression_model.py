from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml_pipeline.base_trainer import BaseModelTrainer


class LinearRegressionModel(BaseModelTrainer):
    """Ordinary least squares linear regression trainer.

    The ``nan_fill`` parameter controls the NaN handling, so the config
    decides it, not this class. When ``nan_fill`` is set (for example
    ``"mean"``), any NaN left by a ``keep_nan`` imputer is filled with that
    SimpleImputer strategy. When it is ``null``, no fill is added and
    LinearRegression fails if the preprocessor keeps NaN.
    """

    def build_estimator(self):
        params = dict(self.params)
        nan_fill = params.pop("nan_fill", None)
        estimator = LinearRegression(**params)
        if nan_fill is None:
            return estimator
        return Pipeline(
            [
                ("nan_fill", SimpleImputer(strategy=nan_fill)),
                ("regressor", estimator),
            ]
        )
