from sklearn.neighbors import KNeighborsRegressor

from ml_pipeline.base_trainer import BaseModelTrainer


class NearestNeighboursModel(BaseModelTrainer):
    """K-nearest neighbours regression trainer."""

    def build_estimator(self):
        return KNeighborsRegressor(**self.params)