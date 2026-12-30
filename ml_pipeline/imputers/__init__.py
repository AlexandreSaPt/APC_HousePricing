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


def create_imputer(spec):
    """Create an imputer from a name or a {"name": ..., ...} config object."""
    if isinstance(spec, dict):
        params = dict(spec)
        name = params.pop("name", None)
        if name is None:
            raise ValueError("Imputer config object needs a 'name' key.")
    else:
        name = spec
        params = {}

    if name not in IMPUTERS:
        known = ", ".join(sorted(IMPUTERS))
        raise ValueError(f"Unknown imputer '{name}'. Known imputers: {known}")
    return IMPUTERS[name](**params)


__all__ = ["IMPUTERS", "BaseImputer", "create_imputer"]
