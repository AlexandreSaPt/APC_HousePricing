from sklearn.linear_model import LinearRegression

from ml_pipeline.base_trainer import BaseModelTrainer
from ml_pipeline.models.linear_base import build_linear_estimator


class LinearRegressionModel(BaseModelTrainer):
    """Ordinary least squares linear regression trainer."""

    def build_estimator(self):
        return build_linear_estimator(LinearRegression, self.params)
