"""Model registry: name -> model class.

Register a third-party model by decorating the class::

    from smartsurv.models.registry import register
    from smartsurv.models.base import SurvivalModel

    @register("my_model", family="tabular", role="supp")
    class MyModel(SurvivalModel):
        ...

Then ``smartsurv run --model my_model`` picks it up automatically.
"""
from typing import Dict, Type

from .base import SurvivalModel

REGISTRY: Dict[str, Type[SurvivalModel]] = {}


def register(name: str, family: str = "tabular", role: str = "main"):
    def decorator(cls: Type[SurvivalModel]) -> Type[SurvivalModel]:
        cls.name = name
        cls.family = family
        cls.role = role
        REGISTRY[name] = cls
        return cls
    return decorator


def get_model(name: str) -> SurvivalModel:
    if name not in REGISTRY:
        raise KeyError(f"model {name!r} not registered; available: {sorted(REGISTRY)}")
    return REGISTRY[name]()


def list_models(role: str = None):
    return sorted(n for n, c in REGISTRY.items() if role is None or c.role == role)


# Import model implementations so registration populates the registry.
from . import tabular, sequence  # noqa: E402,F401
