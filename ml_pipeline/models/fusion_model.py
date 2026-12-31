import joblib
import numpy as np


class FusionModel:
    """Weighted average of model groups.

    Each group is averaged first (for example the linear group is the mean of
    linear_regression, ridge, and lasso). The group predictions are then
    combined with the given weights.
    """

    def __init__(self, name, members, groups, weights):
        self.name = name
        self.members = members
        self.groups = groups
        self.weights = weights

    def predict(self, X):
        group_predictions = {}
        for group, member_names in self.groups.items():
            preds = [
                np.asarray(self.members[name].predict(X), dtype=float)
                for name in member_names
            ]
            group_predictions[group] = np.mean(preds, axis=0)

        total = None
        for group, weight in self.weights.items():
            term = weight * group_predictions[group]
            total = term if total is None else total + term
        return total

    def save(self, filepath):
        payload = {
            "class": f"{type(self).__module__}:{type(self).__name__}",
            "name": self.name,
            "groups": self.groups,
            "weights": self.weights,
            "members": self.members,
        }
        joblib.dump(payload, filepath)


def load_fusion(filepath):
    """Load a saved fusion model and return it ready to predict."""
    payload = joblib.load(filepath)
    return FusionModel(
        name=payload["name"],
        members=payload["members"],
        groups=payload["groups"],
        weights=payload["weights"],
    )
