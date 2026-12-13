"""ketjet: a high-performance differentiable quantum statevector simulator.

The public API grows sprint by sprint; see ``plan.md`` in the repository for the roadmap.
"""

from ketjet.circuit import Circuit
from ketjet.statevector import MAX_QUBITS, state_nbytes, zero_state
from ketjet.threads import native_info, set_num_threads

__version__ = "0.2.0"

__all__ = [
    "MAX_QUBITS",
    "Circuit",
    "__version__",
    "native_info",
    "set_num_threads",
    "state_nbytes",
    "zero_state",
]
