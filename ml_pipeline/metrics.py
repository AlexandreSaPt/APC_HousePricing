import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

METRIC_KEYS = ("mae", "rmse", "rmsle", "r2", "mape_pct")
LOWER_IS_BETTER = ("mae", "rmse", "rmsle", "mape_pct")


def validate_selection_metric(metric):
    """Raise a clear error when the configured selection metric is unknown."""
    if metric not in METRIC_KEYS:
        raise ValueError(
            f"Unknown selection_metric '{metric}'. "
            f"Supported metrics: {', '.join(METRIC_KEYS)}."
        )


def is_better(score, best_score, metric):
    """Return True when score beats best_score according to the metric."""
    if best_score is None:
        return True
    if metric in LOWER_IS_BETTER:
        return score < best_score
    return score > best_score


def evaluate_predictions(y_true, y_pred):
    """Return regression metrics shared by the runner and the notebook."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    y_pred_positive = np.clip(y_pred, 0, None)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "rmsle": float(
            root_mean_squared_error(np.log1p(y_true), np.log1p(y_pred_positive))
        ),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": float(
            np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        ),
    }
