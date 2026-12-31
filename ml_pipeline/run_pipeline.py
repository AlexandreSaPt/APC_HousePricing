import argparse
import importlib
import itertools
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml_pipeline.data import (
    DEFAULT_DATASET,
    PROJECT_ROOT,
    dataset_model_config_paths,
    dataset_paths,
    list_datasets,
    load_config,
    load_dataset,
    load_imputer_config,
    load_or_create_split,
    split_signature,
)
from ml_pipeline.fusion import run_fusion, validate_fusion_models
from ml_pipeline.metrics import (
    LOWER_IS_BETTER,
    METRIC_KEYS,
    evaluate_predictions,
    is_better,
    validate_selection_metric,
)
from ml_pipeline.preprocessing import build_preprocessor, columns_with_nan


BASE_DIR = Path(__file__).resolve().parent


def load_trainer_class(path):
    module_name, class_name = path.split(":")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def expand_sweep(params, sweep):
    keys = list(sweep)
    for values in itertools.product(*(sweep[key] for key in keys)):
        yield {**params, **dict(zip(keys, values))}


def make_preprocessor_factory(
    columns,
    pipeline_config,
    imputers,
    binary_imputer=None,
    knn_options=None,
    nan_columns=None,
):
    return lambda: build_preprocessor(
        columns,
        pipeline_config,
        imputers,
        binary_imputer,
        knn_options,
        nan_columns=nan_columns,
    )


def merge_results(path, new_rows, signature):
    """Write new_rows to path, keeping the saved rows of the other models.

    All old rows of a model that was just run are replaced. Each new row
    records the split signature; kept rows from a different or unknown split
    are reported, because their scores may not be comparable.
    """
    new = pd.DataFrame(new_rows).assign(split_signature=signature)
    if path.exists():
        old = pd.read_csv(path)
        kept = old[~old["model"].isin(new["model"])]
        if not kept.empty:
            if "split_signature" in kept.columns:
                unverified = kept[kept["split_signature"] != signature]
            else:
                unverified = kept
            if not unverified.empty:
                names = ", ".join(unverified["model"].unique())
                print(
                    f"WARNING: {path.name} keeps rows from a different or "
                    f"unknown split for: {names}. Rerun these models before "
                    "comparing their scores."
                )
            new = pd.concat([kept, new], ignore_index=True)
    new.to_csv(path, index=False)


def run_model_sweeps(
    pipeline_config,
    results_dir,
    X_train,
    y_train,
    X_val,
    y_val,
    preprocessor_factory,
    model_config_paths,
    only_models=None,
):
    """Run each model sweep on the train set and score it on validation.

    Keep the top N parameter sets per model and write them to
    <name>_top_params.json. No test data is used here.
    model_config_paths lists the model config files for the selected dataset.
    only_models limits the run to the given model names (None = all models).
    """
    metric = pipeline_config["selection_metric"]
    top_n = pipeline_config.get("top_n_params", 3)
    results = {}
    seen_names = []

    for config_path in model_config_paths:
        model_config = json.loads(config_path.read_text(encoding="utf-8"))
        name = model_config.get("name", config_path.stem[: -len("_config")])
        seen_names.append(name)
        if only_models is not None and name not in only_models:
            continue

        trainer_cls = load_trainer_class(model_config["model"])
        print(f"=== {name}: validation sweep ===")

        rows = []
        for params in expand_sweep(
            model_config.get("params", {}), model_config.get("sweep", {})
        ):
            trainer = trainer_cls(
                name=name, params=params, preprocessor_factory=preprocessor_factory
            )
            trainer.train(X_train, y_train)
            scores = trainer.evaluate(X_val, y_val)
            rows.append({**params, **scores})
            print(f"  {params} -> {metric}={scores[metric]:.4f}")

        pd.DataFrame(rows).to_csv(
            results_dir / f"{name}_sweep_results.csv", index=False
        )

        ranked = sorted(
            rows, key=lambda row: row[metric], reverse=metric not in LOWER_IS_BETTER
        )
        top_rows = ranked[:top_n]
        param_keys = list(
            dict.fromkeys(
                list(model_config.get("params", {}))
                + list(model_config.get("sweep", {}))
            )
        )
        top_params = [{key: row[key] for key in param_keys} for row in top_rows]
        (results_dir / f"{name}_top_params.json").write_text(
            json.dumps(top_params, indent=2), encoding="utf-8"
        )
        for params, row in zip(top_params, top_rows):
            print(f"  top {name}: {params} ({metric}={row[metric]:.4f})")
        results[name] = {"class": model_config["model"], "params": top_params}

    if only_models is not None:
        unknown = [name for name in only_models if name not in seen_names]
        if unknown:
            raise ValueError(
                f"Unknown model name(s): {', '.join(unknown)}. "
                f"Available models: {', '.join(seen_names)}."
            )

    return results


def build_imputer_grid(imputer_config, imputers):
    """Return every imputer combination from the simple grid and KNN presets.

    Each combo is the full mapping of numeric column to imputer spec.
    Columns outside imputer_sweep keep their default from imputers.
    An empty sweep gives one combo with the defaults only, followed by any
    KNN presets in knn_sweep.
    """
    sweep = imputer_config.get("imputer_sweep", {})
    columns = list(sweep)
    if not columns:
        combos = [dict(imputers)]
    else:
        combos = [
            {**imputers, **dict(zip(columns, values))}
            for values in itertools.product(
                *(sweep[column] for column in columns)
            )
        ]

    knn_sweep = imputer_config.get("knn_sweep") or {}
    knn_columns = list(knn_sweep.get("columns", []))
    for candidate in knn_sweep.get("candidates", []):
        combo = dict(imputers)
        for column in knn_columns:
            spec = {"name": "knn", "n_neighbors": candidate["n_neighbors"]}
            if "weights" in candidate:
                spec["weights"] = candidate["weights"]
            combo[column] = spec
        combos.append(combo)
    return combos


def warn_sweep_without_nan(X_train, imputer_config):
    """Warn about swept columns that have no NaN in the training data."""
    for column in imputer_config.get("imputer_sweep", {}):
        if X_train[column].isna().sum() == 0:
            print(
                f"WARNING: column '{column}' is in imputer_sweep but has no NaN "
                "in the training data. All imputer candidates give the same "
                "result for this column."
            )


def score_folds(model, X_train, y_train, folds, random_state):
    """Score a fresh clone of the model on each cross-validation fold."""
    scores = []
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    for fit_idx, val_idx in splitter.split(X_train):
        fold_model = clone(model)
        fold_model.fit(X_train.iloc[fit_idx], y_train.iloc[fit_idx])
        scores.append(
            evaluate_predictions(
                y_train.iloc[val_idx],
                fold_model.predict(X_train.iloc[val_idx]),
            )
        )
    return scores


def run_joint_sweep(
    pipeline_config,
    imputer_config,
    results_dir,
    model_results,
    imputers,
    X_train,
    y_train,
):
    """Test the top params of each model with compatible imputer combos by CV.

    Cross-validation runs on the train set only. Each fold fits its own
    imputer on its training part. Returns the best config per model.
    """
    metric = pipeline_config["selection_metric"]
    folds = pipeline_config.get("cv_folds", 5)
    random_state = pipeline_config.get("random_state", 42)
    binary_imputer = imputer_config.get("binary_imputer")
    knn_options = imputer_config.get("knn")
    nan_columns = columns_with_nan(X_train, pipeline_config)
    warn_sweep_without_nan(X_train, imputer_config)
    combos = build_imputer_grid(imputer_config, imputers)

    rows = []
    best_per_model = {}
    for name, info in model_results.items():
        model_combos = combos
        if name == "Nearest_Neighbours":
            model_combos = [
                combo for combo in combos if "keep_nan" not in combo.values()
            ]
            if not model_combos:
                raise ValueError(
                    "Nearest_Neighbours needs at least one imputer "
                    "combination without 'keep_nan'."
                )

        trainer_cls = load_trainer_class(info["class"])
        print(
            f"=== {name}: joint sweep "
            f"({len(info['params'])} params x {len(model_combos)} combos "
            f"x {folds} folds) ==="
        )

        for params in info["params"]:
            for trial_imputers in model_combos:
                factory = make_preprocessor_factory(
                    X_train.columns,
                    pipeline_config,
                    trial_imputers,
                    binary_imputer,
                    knn_options,
                    nan_columns=nan_columns,
                )
                trainer = trainer_cls(
                    name=name, params=params, preprocessor_factory=factory
                )
                model = trainer.build_model()
                fold_scores = score_folds(
                    model, X_train, y_train, folds, random_state
                )
                mean_scores = {
                    key: sum(s[key] for s in fold_scores) / len(fold_scores)
                    for key in METRIC_KEYS
                }
                rows.append(
                    {
                        "model": name,
                        "params": json.dumps(params, sort_keys=True),
                        "imputers": json.dumps(trial_imputers, sort_keys=True),
                        **{f"cv_{key}": value for key, value in mean_scores.items()},
                        "fold_scores": json.dumps(fold_scores),
                    }
                )
                print(
                    f"  params={params} imputers={trial_imputers} "
                    f"-> cv_{metric}={mean_scores[metric]:.4f}"
                )

                best = best_per_model.get(name)
                if is_better(
                    mean_scores[metric], best["score"] if best else None, metric
                ):
                    best_per_model[name] = {
                        "score": mean_scores[metric],
                        "params": params,
                        "trainer_cls": trainer_cls,
                        "imputers": trial_imputers,
                        "binary_imputer": binary_imputer,
                        "knn_options": knn_options,
                    }

    merge_results(
        results_dir / "joint_sweep_results.csv",
        rows,
        split_signature(pipeline_config),
    )
    return best_per_model


def run_final(
    pipeline_config,
    results_dir,
    saved_models_dir,
    best_per_model,
    X_train,
    y_train,
    X_test,
    y_test,
    dataset,
):
    """Fit each model winner on train, report on test once, and save it."""
    metric = pipeline_config["selection_metric"]
    nan_columns = columns_with_nan(X_train, pipeline_config)
    rows = []

    for name, best in best_per_model.items():
        factory = make_preprocessor_factory(
            X_train.columns,
            pipeline_config,
            best["imputers"],
            best.get("binary_imputer"),
            best.get("knn_options"),
            nan_columns=nan_columns,
        )
        trainer = best["trainer_cls"](
            name=name, params=best["params"], preprocessor_factory=factory
        )
        trainer.train(X_train, y_train)
        test_scores = trainer.evaluate(X_test, y_test)
        metadata = {
            "dataset": dataset,
            "split_signature": split_signature(pipeline_config),
        }
        trainer.save(saved_models_dir / f"{name}_best.joblib", metadata=metadata)

        rows.append(
            {
                "model": name,
                "params": json.dumps(best["params"], sort_keys=True),
                "imputers": json.dumps(best["imputers"], sort_keys=True),
                f"cv_{metric}": best["score"],
                **{f"test_{key}": value for key, value in test_scores.items()},
            }
        )
        print(
            f"Final {name}: params={best['params']} imputers={best['imputers']} "
            f"cv_{metric}={best['score']:.4f} test_{metric}={test_scores[metric]:.4f}"
        )

    merge_results(
        results_dir / "final_results.csv",
        rows,
        split_signature(pipeline_config),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and sweep the house price models."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=(
            "Dataset config folder name under ml_pipeline/configs/datasets. "
            f"Defaults to {DEFAULT_DATASET}."
        ),
    )
    parser.add_argument(
        "--model",
        nargs="+",
        default=None,
        help=(
            "Model name or names to run, for example --model xgb or "
            "--model rf xgb. Defaults to all models."
        ),
    )
    parser.add_argument(
        "--fusion-only",
        action="store_true",
        help=(
            "Run only fusion with the saved <name>_best.joblib models. "
            "Skips the validation sweep, joint sweep, and final fits."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.fusion_only and args.model:
        raise SystemExit("--model cannot be used with --fusion-only.")
    dataset = args.dataset
    available = list_datasets()
    if dataset not in available:
        options = ", ".join(available) if available else "none"
        raise SystemExit(
            f"Unknown dataset '{dataset}'. Available datasets: {options}."
        )
    pipeline_path, imputer_path = dataset_paths(dataset)
    pipeline_config = load_config(pipeline_path)
    validate_selection_metric(pipeline_config["selection_metric"])
    imputer_config = load_imputer_config(imputer_path)
    model_config_paths = dataset_model_config_paths(dataset)
    if not model_config_paths:
        raise ValueError(f"No model config files found for dataset '{dataset}'.")
    print(f"Dataset: {dataset}")
    saved_models_dir = PROJECT_ROOT / pipeline_config["saved_models_dir"]
    results_dir = PROJECT_ROOT / pipeline_config["results_dir"]
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(pipeline_config)
    X_train, X_val, X_test, y_train, y_val, y_test = load_or_create_split(
        X, y, pipeline_config
    )

    imputers = dict(imputer_config["imputers"])
    binary_imputer = imputer_config.get("binary_imputer")
    knn_options = imputer_config.get("knn")
    nan_columns = columns_with_nan(X_train, pipeline_config)
    preprocessor_factory = make_preprocessor_factory(
        X_train.columns,
        pipeline_config,
        imputers,
        binary_imputer,
        knn_options,
        nan_columns=nan_columns,
    )

    if args.fusion_only:
        models = validate_fusion_models(
            pipeline_config, saved_models_dir, X_test, dataset
        )
        run_fusion(
            pipeline_config,
            saved_models_dir,
            results_dir,
            X_train,
            y_train,
            X_test,
            y_test,
            models=models,
        )
        return

    model_results = run_model_sweeps(
        pipeline_config,
        results_dir,
        X_train,
        y_train,
        X_val,
        y_val,
        preprocessor_factory,
        model_config_paths=model_config_paths,
        only_models=args.model,
    )
    best_per_model = run_joint_sweep(
        pipeline_config,
        imputer_config,
        results_dir,
        model_results,
        imputers,
        X_train,
        y_train,
    )
    run_final(
        pipeline_config,
        results_dir,
        saved_models_dir,
        best_per_model,
        X_train,
        y_train,
        X_test,
        y_test,
        dataset=dataset,
    )
    if not (pipeline_config.get("fusion") or {}).get("groups"):
        return
    try:
        models = validate_fusion_models(
            pipeline_config, saved_models_dir, X_test, dataset
        )
    except (FileNotFoundError, ValueError) as exc:
        print(
            f"Skipping fusion: {exc} Any existing fusion results were not "
            "updated."
        )
        return
    run_fusion(
        pipeline_config,
        saved_models_dir,
        results_dir,
        X_train,
        y_train,
        X_test,
        y_test,
        models=models,
    )


if __name__ == "__main__":
    main()