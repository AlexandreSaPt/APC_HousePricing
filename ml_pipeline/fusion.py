import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

from ml_pipeline.data import split_signature
from ml_pipeline.metrics import (
    LOWER_IS_BETTER,
    METRIC_KEYS,
    evaluate_predictions,
    is_better,
)
from ml_pipeline.models.fusion_model import FusionModel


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


def validate_fusion_models(
    pipeline_config, saved_models_dir, X_test, dataset
):
    """Check the saved models needed for fusion and return them by name.

    A missing file, a wrong model name, or a model that cannot make finite
    predictions stops the run. Dataset and split metadata are checked when the
    saved file has them; older files without metadata get a warning.
    """
    fusion_config = pipeline_config.get("fusion") or {}
    groups = fusion_config.get("groups", {})
    if not groups:
        raise ValueError(
            "Cannot run fusion: pipeline_config has no fusion groups."
        )

    expected_signature = split_signature(pipeline_config)
    names = list(dict.fromkeys(
        name for group_names in groups.values() for name in group_names
    ))
    models = {}

    for name in names:
        path = saved_models_dir / f"{name}_best.joblib"
        if not path.is_file():
            raise FileNotFoundError(
                f"Cannot run fusion: missing saved model file: {path}."
            )
        print(f"Checking saved model '{name}' from {path}")
        try:
            payload = joblib.load(path)
        except Exception as exc:
            raise ValueError(f"Cannot load saved model '{name}' from {path}: {exc}")
        if not isinstance(payload, dict) or "model" not in payload:
            raise ValueError(
                f"Saved model '{name}' has no 'model' entry: {path}"
            )
        if payload.get("name") != name:
            raise ValueError(
                f"Saved model file '{name}_best.joblib' has model name "
                f"'{payload.get('name')}'."
            )
        model = payload["model"]
        if model is None or not hasattr(model, "predict"):
            raise ValueError(
                f"Saved model '{name}' has no usable predict method: {path}"
            )

        saved_dataset = payload.get("dataset")
        if saved_dataset is None:
            print(
                f"WARNING: Cannot check the dataset for saved model '{name}': "
                "the file has no dataset metadata."
            )
        elif saved_dataset != dataset:
            raise ValueError(
                f"Saved model '{name}' was trained for dataset "
                f"'{saved_dataset}', not '{dataset}'."
            )

        saved_signature = payload.get("split_signature")
        if saved_signature is None:
            print(
                f"WARNING: Cannot check the split for saved model '{name}': "
                "the file has no split signature. Use the same split as the "
                "other models."
            )
        elif saved_signature != expected_signature:
            raise ValueError(
                f"Saved model '{name}' does not match the current split for "
                f"dataset '{dataset}'. Retrain it with the current split."
            )

        try:
            predictions = np.asarray(model.predict(X_test), dtype=float)
        except Exception as exc:
            raise ValueError(
                f"Saved model '{name}' cannot predict on X_test: {exc}"
            )
        if predictions.shape != (len(X_test),):
            raise ValueError(
                f"Saved model '{name}' returned predictions with shape "
                f"{predictions.shape}; expected ({len(X_test)},)."
            )
        if not np.all(np.isfinite(predictions)):
            raise ValueError(
                f"Saved model '{name}' returned NaN or infinite predictions."
            )
        models[name] = model

    return models


def run_fusion(
    pipeline_config,
    saved_models_dir,
    results_dir,
    X_train,
    y_train,
    X_test,
    y_test,
    models=None,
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

    if models is None:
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
        if is_better(scores[metric], best_score, metric):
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
