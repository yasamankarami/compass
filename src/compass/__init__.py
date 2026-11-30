from importlib.metadata import PackageNotFoundError, version

# Name of the package on PyPI, which differs from the module name: "compass"
# is taken there. Install with `pip install mdcompass`, import as `compass`.
__distribution__ = "mdcompass"

try:
    __version__ = version(__distribution__)
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError
