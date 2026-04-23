"""Herbarium label-masking method registry."""

from .leafmachine2 import LeafMachine2Method
from .hespi import HespiMethod
from .plantsam import PlantSAMMethod
from .custom import CustomMethod

REGISTRY = {
    "leafmachine2": LeafMachine2Method,
    "hespi": HespiMethod,
    "plantsam": PlantSAMMethod,
    "custom": CustomMethod,
}

__all__ = [
    "LeafMachine2Method",
    "HespiMethod",
    "PlantSAMMethod",
    "CustomMethod",
    "REGISTRY",
]
