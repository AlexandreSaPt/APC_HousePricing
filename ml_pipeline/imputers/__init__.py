from ml_pipeline.imputers.base_imputer import BaseImputer
from ml_pipeline.imputers.constant_imputer import ConstantImputer
from ml_pipeline.imputers.keep_nan_imputer import KeepNanImputer
from ml_pipeline.imputers.mean_imputer import MeanImputer
from ml_pipeline.imputers.median_imputer import MedianImputer

IMPUTERS = {
    MedianImputer.name: MedianImputer,
    MeanImputer.name: MeanImputer,
    ConstantImputer.name: ConstantImputer,
    KeepNanImputer.name: KeepNanImputer,
}


def imputer_name(spec):
    """Return the imputer name from a string or config object."""
    if isinstance(spec, dict):
        name = spec.get("name")
        if name is None:
            raise ValueError("Imputer config object needs a 'name' key.")
        return name
    return spec


def is_knn_imputer(spec):
    """Return True when the imputer spec selects the block KNN imputer."""
    return imputer_name(spec) == "knn"


def create_imputer(spec):
    """Create a single-column imputer from a name or config object."""
    if isinstance(spec, dict):
        params = dict(spec)
        name = params.pop("name", None)
        if name is None:
            raise ValueError("Imputer config object needs a 'name' key.")
    else:
        name = spec
        params = {}

    if name not in IMPUTERS:
        if name == "knn":
            raise ValueError(
                "The 'knn' imputer works on several columns and is built by "
                "the preprocessor, not by create_imputer()."
            )
        known = ", ".join(sorted(IMPUTERS))
        raise ValueError(f"Unknown imputer '{name}'. Known imputers: {known}")
    return IMPUTERS[name](**params)


__all__ = [
    "IMPUTERS",
    "BaseImputer",
    "create_imputer",
    "imputer_name",
    "is_knn_imputer",
]
