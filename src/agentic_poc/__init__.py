"""Agentic Engineering Intelligence System."""

import warnings
from importlib.metadata import PackageNotFoundError, version

# chromadb 0.5.x accesses `self.model_fields` on a Pydantic model instance,
# which is deprecated in Pydantic v2.11+.  Upstream fix is pending; silence
# the warning so it does not flood the console on every memory operation.
warnings.filterwarnings(
    "ignore",
    message="Accessing the 'model_fields' attribute on the instance is deprecated",
    category=DeprecationWarning,
    module=r"chromadb\.",
)

try:
    __version__ = version("agentic-poc")
except PackageNotFoundError:
    __version__ = "0.1.0"
