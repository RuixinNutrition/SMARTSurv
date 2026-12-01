"""SMARTSurv: installable landmark dynamic-survival benchmark harness."""
from . import config, datasets, protocol, metrics, runner  # noqa: F401
from .models.registry import register, get_model, list_models  # noqa: F401

__version__ = "0.1.0"
