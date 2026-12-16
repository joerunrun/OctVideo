from . import datasets
from . import models
from . import trainers
from . import utils

__all__ = [
    "datasets",
    "models",
    "trainers",
    "utils",
    "run_training",
    "run_training_with_auto_retry",
]


def __getattr__(name):
    if name in ("run_training", "run_training_with_auto_retry"):
        from playground import api

        return getattr(api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
