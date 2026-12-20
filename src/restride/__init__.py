"""Same numbers, same answer: finds tensor operators whose results depend on memory layout."""

from .arena import Arena, Layout, draw
from .hunt import check, hunt
from .oracle import Call, Failure, Oracle, Skip
from .shrink import shrink

__version__ = "0.1.0"
__all__ = ["Arena", "Call", "Failure", "Layout", "Oracle", "Skip", "check", "draw", "hunt", "shrink"]
