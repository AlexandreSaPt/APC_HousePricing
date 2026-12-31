import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd

from ml_pipeline import run_pipeline


class FusionOnlyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.datasets_dir = self.root / "datasets"
        self.models_dir = self.root / "models"
        self.dataset_dir = self.datasets_dir / "smoke"
        self.override_dir = self.dataset_dir / "models"
        self.saved_models_dir = self.root / "saved_models"
        self.results_dir = self.root / "results"
        self.override_dir.mkdir(parents=True)
        self.models_dir.mkdir(parents=True)

        rng = np.random.default_rng(42)
        n = 120
        frame = pd.DataFrame(
            {
                "x1": rng.normal(10, 2, n),
                "x2": rng.normal(5, 1, n),
                "x3": rng.normal(20, 4, n),
            }
        )
        price = (
            1000
            + 50 * frame["x1"]
            + 30 * frame["x2"]
            + 10 * frame["x3"]
            + rng.normal(0, 20, n)
        )
        frame["price"] = np.clip(price, 100, None)
        self.raw_path = self.root / "raw.csv"
        frame.to_csv(self.raw_path, index=False)

        pipeline_config = {
            "data_path": str(self.raw_path),
            "cleaned_data_path": str(self.root / "cleaned.csv"),
            "target": "price",
            "price_limit": None,
            "drop_columns": [],
            "cleaning": {},
            "sample_rows": None,
            "test_size": 0.2,
            "validation_size": 0.2,
            "cv_folds": 3,
            "top_n_params": 1,
            "random_state": 42,
            "split_file": str(self.root / "split.json"),
            "selection_metric": "rmsle",
            "saved_models_dir": str(self.saved_models_dir),
            "results_dir": str(self.results_dir),
            "num_cols": ["x1", "x2", "x3"],
            "cat_cols": [],
            "derived_columns": [],
            "fusion": {
                "groups": {
                    "linear": ["linear_regression", "ridge", "lasso"],
                    "rf": ["rf"],
                    "xgb": ["xgb"],
                },
                "weight_step": 0.25,
            },
        }
        imputer_config = {
            "imputers": {"x1": "median", "x2": "median", "x3": "median"},
            "imputer_sweep": {},
            "knn_sweep": {},
        }
        self._write_json(self.dataset_dir / "pipeline_config.json", pipeline_config)
        self._write_json(self.dataset_dir / "imputer_config.json", imputer_config)

        model_configs = {
            "linear_regression_config.json": {
                "model": "ml_pipeline.models.linear_regression_model:LinearRegressionModel",
                "params": {"nan_fill": "mean", "target_transform": "log1p"},
                "sweep": {"fit_intercept": [True]},
            },
            "ridge_config.json": {
                "model": "ml_pipeline.models.ridge_model:RidgeModel",
                "params": {"nan_fill": "mean", "target_transform": "log1p"},
                "sweep": {"alpha": [1.0]},
            },
            "lasso_config.json": {
                "model": "ml_pipeline.models.lasso_model:LassoModel",
                "params": {
                    "nan_fill": "mean",
                    "target_transform": "log1p",
                    "max_iter": 2000,
                },
                "sweep": {"alpha": [0.01]},
            },
            "rf_config.json": {
                "name": "rf",
                "model": "ml_pipeline.models.rf_model:RFModel",
                "params": {
                    "n_estimators": 5,
                    "max_depth": 4,
                    "n_jobs": 1,
                },
                "sweep": {},
            },
            "xgb_config.json": {
                "model": "ml_pipeline.models.xgb_model:XGBModel",
                "params": {},
                "sweep": {
                    "n_estimators": [5],
                    "max_depth": [2],
                    "learning_rate": [0.1],
                    "n_jobs": [1],
                    "verbosity": [0],
                },
            },
        }
        for filename, content in model_configs.items():
            self._write_json(self.override_dir / filename, content)

        self.patches = [
            mock.patch("ml_pipeline.data.DATASETS_DIR", self.datasets_dir),
            mock.patch("ml_pipeline.data.MODELS_DIR", self.models_dir),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.temp.cleanup()

    @staticmethod
    def _write_json(path, content):
        path.write_text(json.dumps(content), encoding="utf-8")

    def _run(self, extra_args=()):
        argv = ["run_pipeline", "--dataset", "smoke", *extra_args]
        with mock.patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            run_pipeline.main()

    def test_fusion_only_skips_training_and_matches_normal_run(self):
        self._run()
        normal_results = (self.results_dir / "fusion_results.csv").read_bytes()
        normal_sweep = (self.results_dir / "fusion_sweep_results.csv").read_bytes()

        payload = joblib.load(self.saved_models_dir / "xgb_best.joblib")
        self.assertEqual(payload["dataset"], "smoke")
        self.assertIn("split_signature", payload)

        fail = AssertionError("training step must not run with --fusion-only")
        with mock.patch.object(
            run_pipeline, "run_model_sweeps", side_effect=fail
        ), mock.patch.object(
            run_pipeline, "run_joint_sweep", side_effect=fail
        ), mock.patch.object(
            run_pipeline, "run_final", side_effect=fail
        ):
            self._run(["--fusion-only"])

        self.assertEqual(
            (self.results_dir / "fusion_results.csv").read_bytes(),
            normal_results,
        )
        self.assertEqual(
            (self.results_dir / "fusion_sweep_results.csv").read_bytes(),
            normal_sweep,
        )

        with self.assertRaises(SystemExit):
            self._run(["--fusion-only", "--model", "xgb"])

    def test_validation_checks_saved_models(self):
        self._run()
        model_path = self.saved_models_dir / "xgb_best.joblib"
        original = model_path.read_bytes()

        model_path.unlink()
        with self.assertRaises(FileNotFoundError):
            self._run(["--fusion-only"])
        model_path.write_bytes(original)

        payload = joblib.load(model_path)
        payload["dataset"] = "other"
        joblib.dump(payload, model_path)
        with self.assertRaises(ValueError):
            self._run(["--fusion-only"])

        payload = joblib.load(model_path)
        payload["name"] = "wrong"
        joblib.dump(payload, model_path)
        with self.assertRaises(ValueError):
            self._run(["--fusion-only"])

        payload = joblib.load(model_path)
        payload["model"] = object()
        joblib.dump(payload, model_path)
        with self.assertRaises(ValueError):
            self._run(["--fusion-only"])

        model_path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
