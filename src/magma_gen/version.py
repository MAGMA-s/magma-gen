"""Compatibility policy for files produced by this generation package."""
from packaging.version import InvalidVersion, Version

from . import __version__


def validate_generator_version(value: object) -> None:
    if not isinstance(value, str):
        raise ValueError("generator_version must be a package version string")
    try:
        producer = Version(value)
    except InvalidVersion as error:
        raise ValueError(f"Invalid generator_version: {value!r}") from error
    reader = Version(__version__)
    if producer.major != reader.major:
        raise ValueError(
            f"Unsupported generator_version {value!r}: reader {__version__!r} "
            "requires the same major version"
        )
    if producer > reader:
        raise ValueError(
            f"Unsupported generator_version {value!r}: newer than reader {__version__!r}"
        )
