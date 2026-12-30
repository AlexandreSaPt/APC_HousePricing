import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def _log(y):
    y = np.asarray(y)
    if np.any(y <= 0):
        raise ValueError(
            "target_transform='log' needs positive target values. "
            "Use 'log1p' for targets that can be zero."
        )
    return np.log(y)


TARGET_TRANSFORMS = {
    "none": None,
    "log1p": (np.log1p, np.expm1),
    "log": (_log, np.exp),
}


def build_linear_estimator(estimator, params):
    """Wrap a linear estimator with the config-driven nan_fill and target_transform.

    Both settings are read from params and removed before the estimator is
    built, so they do not reach the sklearn estimator.
    - nan_fill: SimpleImputer strategy for NaN left by a keep_nan imputer.
      None adds no fill.
    - target_transform: "none", "log1p" or "log". The transform is applied on
      y at fit time and inverted at predict time, so predictions and metrics
      stay in EUR. The wrapper is saved inside the model.
    """
    params = dict(params)
    nan_fill = params.pop("nan_fill", None)
    transform_name = params.pop("target_transform", "none")
    if transform_name not in TARGET_TRANSFORMS:
        raise ValueError(
            f"Unknown target_transform '{transform_name}'. "
            f"Options: {', '.join(TARGET_TRANSFORMS)}."
        )

    base = estimator(**params)
    if nan_fill is not None:
        base = Pipeline(
            [
                ("nan_fill", SimpleImputer(strategy=nan_fill)),
                ("regressor", base),
            ]
        )

    transform = TARGET_TRANSFORMS[transform_name]
    if transform is None:
        return base
    func, inverse_func = transform
    return TransformedTargetRegressor(
        regressor=base, func=func, inverse_func=inverse_func
    )
