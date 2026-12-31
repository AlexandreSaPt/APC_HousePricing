import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

from ml_pipeline.metrics import evaluate_predictions
from ml_pipeline.models.fusion_model import FusionModel

LOWER_IS_BETTER = ("mae", "rmse", "rmsle", "mape_pct")
METRIC_KEYS = ("mae", "rmse", "rmsle", "r2", "mape_pct")


def _compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for value in range(total + 1):
        for rest in _compositions(total - value, parts - 1):
            yield (value,) + rest


def weight_grid(groups, step):
    """Yield weight dicts that sum to 1 on the given grid step."""
    units = int(round(1.0 / step))
    if units < 1 or abs(units * step - 1.0) > 1e-9:
        raise ValueError(
            f"fusion.weight_step must divide 1 evenly, got {step}."
        )
    for parts in _compositions(units, len(groups)):
        yield {
            group: part / units for group, part in zip(groups, parts)
        }


def _is_better(score, best_score, metric):
    if best_score is None:
        return True
    if metric in LOWER_IS_BETTER:
        return score < best_score
    return score > best_score


def out_of_fold_predictions(models, X_train, y_train, folds, random_state):
    """Return out-of-fold predictions for each member model on the train set."""
    predictions = {
        name: np.zeros(len(X_train), dtype=float) for name in models
    }
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    for fit_idx, val_idx in splitter.split(X_train):
        X_fit = X_train.iloc[fit_idx]
        y_fit = y_train.iloc[fit_idx]
        X_val = X_train.iloc[val_idx]
        for name, model in models.items():
            fold_model = clone(model)
            fold_model.fit(X_fit, y_fit)
            predictions[name][val_idx] = fold_model.predict(X_val)
    return predictions


def run_fusion(
    pipeline_config,
    saved_models_dir,
    results_dir,
    X_train,
    y_train,
    X_test,
    y_test,
):
    """Sweep the weighted average of the tuned models and report on test once."""
    fusion_config = pipeline_config.get("fusion")
    if not fusion_config:
        return None

    groups = fusion_config.get("groups", {})
    if not groups:
        print("Skipping fusion: no groups in pipeline_config fusion setting.")
        return None

    metric = pipeline_config["selection_metric"]
    folds = pipeline_config.get("cv_folds", 5)
    random_state = pipeline_config.get("random_state", 42)
    step = fusion_config.get("weight_step", 0.05)

    paths = {}
    missing = []
    for group, names in groups.items():
        for name in names:
            path = saved_models_dir / f"{name}_best.joblib"
            if path.exists():
                paths[name] = path
            else:
                missing.append(name)
    if missing:
        print(
            "Skipping fusion: missing saved models: "
            + ", ".join(sorted(set(missing)))
            + "."
        )
        return None

    models = {name: joblib.load(path)["model"] for name, path in paths.items()}

    oof = out_of_fold_predictions(
        models, X_train, y_train, folds, random_state
    )
    group_oof = {}
    for group, member_names in groups.items():
        group_oof[group] = np.mean(
            [oof[name] for name in member_names], axis=0
        )

    rows = []
    best_weights = None
    best_score = None
    for weights in weight_grid(groups, step):
        prediction = np.zeros(len(X_train), dtype=float)
        for group, weight in weights.items():
            prediction += weight * group_oof[group]
        scores = evaluate_predictions(y_train, prediction)
        row = {f"w_{group}": value for group, value in weights.items()}
        row.update({f"cv_{key}": scores[key] for key in METRIC_KEYS})
        rows.append(row)
        if _is_better(scores[metric], best_score, metric):
            best_score = scores[metric]
            best_weights = dict(weights)

    sweep_df = pd.DataFrame(rows).sort_values(
        f"cv_{metric}", ascending=metric in LOWER_IS_BETTER
    )
    sweep_df.to_csv(results_dir / "fusion_sweep_results.csv", index=False)

    fusion_model = FusionModel(
        name="fusion",
        members=models,
        groups=groups,
        weights=best_weights,
    )
    test_scores = evaluate_predictions(y_test, fusion_model.predict(X_test))
    fusion_model.save(saved_models_dir / "fusion_best.joblib")

    result_row = {
        "model": "fusion",
        "groups": json.dumps(groups, sort_keys=True),
        "weights": json.dumps(best_weights, sort_keys=True),
        f"cv_{metric}": best_score,
        **{f"test_{key}": value for key, value in test_scores.items()},
    }
    pd.DataFrame([result_row]).to_csv(
        results_dir / "fusion_results.csv", index=False
    )
    print(
        f"Fusion weights={best_weights} "
        f"cv_{metric}={best_score:.4f} test_{metric}={test_scores[metric]:.4f}"
    )
    return fusion_model
