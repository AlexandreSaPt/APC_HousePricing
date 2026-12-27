from sklearn.linear_model import Ridge

from ml_pipeline.base_trainer import BaseModelTrainer
from ml_pipeline.models.linear_base import build_linear_estimator


class RidgeModel(BaseModelTrainer):
    """Ridge regression (L2 penalty) trainer."""

    def build_estimator(self):
        return build_linear_estimator(Ridge, self.params)
