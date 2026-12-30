from sklearn.linear_model import Lasso

from ml_pipeline.base_trainer import BaseModelTrainer
from ml_pipeline.models.linear_base import build_linear_estimator


class LassoModel(BaseModelTrainer):
    """Lasso regression (L1 penalty) trainer."""

    def build_estimator(self):
        return build_linear_estimator(Lasso, self.params)
