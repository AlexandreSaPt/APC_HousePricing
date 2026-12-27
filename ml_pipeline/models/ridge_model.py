from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from ml_pipeline.base_trainer import BaseModelTrainer


class RidgeModel(BaseModelTrainer):
    """Ridge regression (L2 penalty) trainer.

    The ``nan_fill`` parameter controls NaN handling, so the config decides
    it. When it is set (for example ``"mean"``), any NaN left by a ``keep_nan``
    imputer is filled with that SimpleImputer strategy. When it is ``null``,
    no fill is added.
    """

    def build_estimator(self):
        params = dict(self.params)
        nan_fill = params.pop("nan_fill", None)
        estimator = Ridge(**params)
        if nan_fill is None:
            return estimator
        return Pipeline(
            [
                ("nan_fill", SimpleImputer(strategy=nan_fill)),
                ("regressor", estimator),
            ]
        )
