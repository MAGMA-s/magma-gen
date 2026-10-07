"""Generation package identity comes from the installed distribution metadata."""
from importlib import metadata

__version__ = metadata.version("magma_gen")
