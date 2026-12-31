import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor

from ml_pipeline.base_trainer import BaseModelTrainer


class RFModel(BaseModelTrainer):
    """Random Forest trainer with a log-transformed target."""

    def build_estimator(self):
        params = {"random_state": 42, **self.params}
        return TransformedTargetRegressor(
            regressor=RandomForestRegressor(**params),
            func=np.log1p,
            inverse_func=np.expm1,
        )