from sklearn.ensemble import RandomForestRegressor

from ml_pipeline.base_trainer import BaseModelTrainer


class RFModel(BaseModelTrainer):
    """Random Forest trainer."""

    def build_estimator(self):
        params = {"random_state": 42, **self.params}
        return RandomForestRegressor(**params)
