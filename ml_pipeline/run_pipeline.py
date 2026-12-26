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
    IMPUTER_CONFIG_PATH,
    PROJECT_ROOT,
    load_config,
    load_dataset,
    load_imputer_config,
    split_data,
)
from ml_pipeline.metrics import evaluate_predictions
from ml_pipeline.preprocessing import build_preprocessor

BASE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = BASE_DIR / "configs"
SHARED_CONFIG_NAME = "pipeline_config.json"
IMPUTER_CONFIG_NAME = IMPUTER_CONFIG_PATH.name
CHOSEN_IMPUTERS_NAME = "chosen_imputers.json"
METRIC_KEYS = ("mae", "rmse", "r2", "mape_pct")
LOWER_IS_BETTER = ("mae", "rmse", "mape_pct")


def load_trainer_class(path):
    module_name, class_name = path.split(":")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def expand_sweep(params, sweep):
    keys = list(sweep)
    for values in itertools.product(*(sweep[key] for key in keys)):
        yield {**params, **dict(zip(keys, values))}


def is_better(score, best_score, metric):
    if best_score is None:
        return True
    if metric in LOWER_IS_BETTER:
        return score < best_score
    return score > best_score


def make_preprocessor_factory(columns, pipeline_config, imputers):
    return lambda: build_preprocessor(columns, pipeline_config, imputers)


def select_imputers(
    pipeline_config, imputer_config, X_train, X_val, y_train, y_val, results_dir
):
    """Test each imputer candidate per column with one fixed model."""
    imputers = dict(imputer_config["imputers"])
    sweep = imputer_config.get("imputer_sweep", {})
    if not sweep:
        return imputers

    metric = pipeline_config["selection_metric"]
    selection = imputer_config["imputer_selection"]
    trainer_cls = load_trainer_class(selection["model"])

    rows = []
    for column, candidates in sweep.items():
        best = None
        for candidate in candidates:
            trial_imputers = {**imputers, column: candidate}
            trainer = trainer_cls(
                name="imputer_selection",
                params=selection.get("params", {}),
                preprocessor_factory=make_preprocessor_factory(
                    X_train.columns, pipeline_config, trial_imputers
                ),
            )
            trainer.train(X_train, y_train)
            scores = trainer.evaluate(X_val, y_val)
            rows.append({"column": column, "imputer": candidate, **scores})
            if is_better(scores[metric], best["score"] if best else None, metric):
                best = {"score": scores[metric], "imputer": candidate}
        imputers[column] = best["imputer"]
        print(f"imputer {column}: best '{best['imputer']}' ({metric}={best['score']:.4f})")

    pd.DataFrame(rows).to_csv(results_dir / "imputer_sweep_results.csv", index=False)
    (results_dir / CHOSEN_IMPUTERS_NAME).write_text(
        json.dumps(imputers, indent=2), encoding="utf-8"
    )
    return imputers


def run_model_sweeps(
    pipeline_config,
    results_dir,
    X_train,
    y_train,
    X_val,
    y_val,
    preprocessor_factory,
    only_models=None,
):
    """Run each model sweep on the train set and score it on validation.

    Keep the top N parameter sets per model and write them to
    <name>_top_params.json. No test data is used here.
    only_models limits the run to the given model names (None = all models).
    """
    metric = pipeline_config["selection_metric"]
    top_n = pipeline_config.get("top_n_params", 3)
    results = {}
    seen_names = []

    for config_path in sorted(CONFIG_DIR.glob("*_config.json")):
        if config_path.name in (SHARED_CONFIG_NAME, IMPUTER_CONFIG_NAME):
            continue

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


def build_imputer_combos(imputer_config, imputers):
    """Return the imputer combinations to test jointly with the top params.

    Combos only change columns listed in imputer_sweep. They are:
    the greedy choice, all-at-once candidates, and one-column changes
    from the greedy choice.
    """
    sweep = imputer_config.get("imputer_sweep", {})
    columns = list(sweep)
    if not columns:
        return [{}]

    candidates = imputer_config.get("imputer_candidates")
    if not candidates:
        candidates = sorted({name for names in sweep.values() for name in names})

    greedy = {column: imputers[column] for column in columns}
    combos = []

    def add(combo):
        if combo not in combos:
            combos.append(combo)

    add(greedy)
    for name in candidates:
        add({column: name for column in columns})
    for column in columns:
        for name in candidates:
            add({**greedy, column: name})
    return combos


def score_folds(model, X_train, y_train, folds, random_state):
    """Score a fresh clone of the model on each cross-validation fold."""
    scores = []
    splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    for fit_idx, val_idx in splitter.split(X_train):
        fold_model = clone(model)
        fold_model.fit(
            X_train.iloc[fit_idx], y_train.iloc[fit_idx]
        )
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
    """Test the top params of each model with each imputer combo by CV.

    Cross-validation runs on the train set only. Each fold fits its own
    imputer on its training part. Returns the best config per model.
    """
    metric = pipeline_config["selection_metric"]
    folds = pipeline_config.get("cv_folds", 5)
    random_state = pipeline_config.get("random_state", 42)
    combos = build_imputer_combos(imputer_config, imputers)

    rows = []
    best_per_model = {}
    for name, info in model_results.items():
        trainer_cls = load_trainer_class(info["class"])
        print(
            f"=== {name}: joint sweep "
            f"({len(info['params'])} params x {len(combos)} combos x {folds} folds) ==="
        )
        for params in info["params"]:
            for combo in combos:
                trial_imputers = {**imputers, **combo}
                factory = make_preprocessor_factory(
                    X_train.columns, pipeline_config, trial_imputers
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
                        "imputers": json.dumps(combo, sort_keys=True),
                        **{f"cv_{key}": value for key, value in mean_scores.items()},
                        "fold_scores": json.dumps(fold_scores),
                    }
                )
                print(
                    f"  params={params} imputers={combo} "
                    f"-> cv_{metric}={mean_scores[metric]:.4f}"
                )

                best = best_per_model.get(name)
                if is_better(
                    mean_scores[metric], best["score"] if best else None, metric
                ):
                    best_per_model[name] = {
                        "score": mean_scores[metric],
                        "params": params,
                        "combo": combo,
                        "trainer_cls": trainer_cls,
                        "imputers": trial_imputers,
                    }

    pd.DataFrame(rows).to_csv(results_dir / "joint_sweep_results.csv", index=False)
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
):
    """Fit each model winner on train, report on test once, and save it."""
    metric = pipeline_config["selection_metric"]
    rows = []

    for name, best in best_per_model.items():
        factory = make_preprocessor_factory(
            X_train.columns, pipeline_config, best["imputers"]
        )
        trainer = best["trainer_cls"](
            name=name, params=best["params"], preprocessor_factory=factory
        )
        trainer.train(X_train, y_train)
        test_scores = trainer.evaluate(X_test, y_test)
        trainer.save(saved_models_dir / f"{name}_best.joblib")

        rows.append(
            {
                "model": name,
                "params": json.dumps(best["params"], sort_keys=True),
                "imputers": json.dumps(best["combo"], sort_keys=True),
                f"cv_{metric}": best["score"],
                **{f"test_{key}": value for key, value in test_scores.items()},
            }
        )
        print(
            f"Final {name}: params={best['params']} imputers={best['combo']} "
            f"cv_{metric}={best['score']:.4f} test_{metric}={test_scores[metric]:.4f}"
        )

    pd.DataFrame(rows).to_csv(results_dir / "final_results.csv", index=False)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and sweep the house price models."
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
    return parser.parse_args()


def main():
    args = parse_args()
    pipeline_config = load_config()
    imputer_config = load_imputer_config()
    saved_models_dir = PROJECT_ROOT / pipeline_config["saved_models_dir"]
    results_dir = PROJECT_ROOT / pipeline_config["results_dir"]
    saved_models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(pipeline_config)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        X, y, pipeline_config
    )

    imputers = select_imputers(
        pipeline_config,
        imputer_config,
        X_train,
        X_val,
        y_train,
        y_val,
        results_dir,
    )
    preprocessor_factory = make_preprocessor_factory(
        X_train.columns, pipeline_config, imputers
    )

    model_results = run_model_sweeps(
        pipeline_config,
        results_dir,
        X_train,
        y_train,
        X_val,
        y_val,
        preprocessor_factory,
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
    )


if __name__ == "__main__":
    main()
