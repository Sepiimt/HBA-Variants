# --- Imports ---
from ._base import BaseOptimizer
from .alpha4 import Alpha4CycRhoHBA
from .dmhba import DMHBA
from .ehba import EHBA
from .hba import HBA
from .ihba import IHBA
from .odehba import ODEHBA
from .random import RandomSearch  #> FIX: the module file is `random.py` (was `.random_search`)
from .sfs import SequentialForwardSelection  # NEW(2): baseline

# --- Registry ---
# Config key -> optimizer class. Adding a variant means adding one line here
# and one [optimizer.variants.<key>] table to the config; no script changes.
OPTIMIZERS: dict[str, type[BaseOptimizer]] = {
    "hba": HBA,
    "alpha4": Alpha4CycRhoHBA,
    "ehba": EHBA,
    "ihba": IHBA,
    "odehba": ODEHBA,
    "dmhba": DMHBA,
    "random": RandomSearch,  # NEW(2): baseline, needs an [optimizer.variants.random] table
    "sfs": SequentialForwardSelection,  # NEW(2): baseline, needs an [optimizer.variants.sfs] table
}

# --- All ---
__all__ = ["OPTIMIZERS"]
