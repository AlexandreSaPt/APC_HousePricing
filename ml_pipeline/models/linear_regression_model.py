from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml_pipeline.base_trainer import BaseModelTrainer


class LinearRegressionModel(BaseModelTrainer):
    """Ordinary least squares linear regression trainer.

    The preprocessor can keep NaN when the imputer is ``keep_nan``.
    LinearRegression cannot fit NaN, so the estimator fills any remaining
    NaN with the column mean. When there is no NaN, this step does nothing.
    """

    def build_estimator(self):
        return Pipeline(
            [
                ("nan_fill", SimpleImputer(strategy="mean")),
                ("regressor", LinearRegression(**self.params)),
            ]
        )
