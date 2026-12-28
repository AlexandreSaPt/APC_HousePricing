from xgboost import XGBRegressor

from ml_pipeline.base_trainer import BaseModelTrainer


class XGBModel(BaseModelTrainer):
    """XGBoost trainer."""

    def build_estimator(self):
        params = {"random_state": 42, **self.params}
        return XGBRegressor(**params)
