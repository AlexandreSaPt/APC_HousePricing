from ml_pipeline.imputers.base_imputer import BaseImputer
from ml_pipeline.imputers.keep_nan_imputer import KeepNanImputer
from ml_pipeline.imputers.mean_imputer import MeanImputer
from ml_pipeline.imputers.median_imputer import MedianImputer

IMPUTERS = {
    MedianImputer.name: MedianImputer,
    MeanImputer.name: MeanImputer,
    KeepNanImputer.name: KeepNanImputer,
}


def create_imputer(name):
    if name not in IMPUTERS:
        known = ", ".join(sorted(IMPUTERS))
        raise ValueError(f"Unknown imputer '{name}'. Known imputers: {known}")
    return IMPUTERS[name]()


__all__ = ["IMPUTERS", "BaseImputer", "create_imputer"]
