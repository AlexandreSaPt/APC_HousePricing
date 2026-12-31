import importlib
from abc import ABC, abstractmethod

import joblib
from sklearn.pipeline import Pipeline

from ml_pipeline.metrics import evaluate_predictions


class BaseModelTrainer(ABC):
    """Abstract blueprint for a single ML model trainer."""

    def __init__(self, name, params, preprocessor_factory=None):
        self.name = name
        self.params = dict(params)
        self.preprocessor_factory = preprocessor_factory
        self.model = None

    @abstractmethod
    def build_estimator(self):
        """Return an unfitted estimator built from self.params."""

    def build_model(self):
        """Build the estimator and add the preprocessor, when one is given."""
        estimator = self.build_estimator()
        if self.preprocessor_factory is None:
            self.model = estimator
        else:
            self.model = Pipeline(
                [
                    ("preprocessor", self.preprocessor_factory()),
                    ("estimator", estimator),
                ]
            )
        return self.model

    def train(self, X_train, y_train):
        """Fit the model on training data and return self."""
        if self.model is None:
            self.build_model()
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):
        """Generate predictions for input features X."""
        if self.model is None:
            raise RuntimeError(f"Model '{self.name}' is not trained or loaded.")
        return self.model.predict(X)

    def evaluate(self, X, y):
        """Return metrics for the predictions on X against y."""
        return evaluate_predictions(y, self.predict(X))

    def save(self, filepath, metadata=None):
        """Persist the trained model, its params, and its class to disk."""
        payload = {
            "class": f"{type(self).__module__}:{type(self).__name__}",
            "name": self.name,
            "params": self.params,
            "model": self.model,
        }
        if metadata:
            payload.update(metadata)
        joblib.dump(payload, filepath)

    @classmethod
    def load(cls, filepath):
        """Load a saved model into a new trainer without training it."""
        payload = joblib.load(filepath)
        trainer = cls(name=payload["name"], params=payload["params"])
        trainer.model = payload["model"]
        return trainer


def load_model(filepath):
    """Load a saved model and return the matching trainer class."""
    payload = joblib.load(filepath)
    module_name, class_name = payload["class"].split(":")
    module = importlib.import_module(module_name)
    trainer = getattr(module, class_name)(
        name=payload["name"], params=payload["params"]
    )
    trainer.model = payload["model"]
    return trainer
