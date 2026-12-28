"""Equilibrium analysis of ideal pin-jointed trusses."""
from .solver import solve, TrussError

__all__ = ["solve", "TrussError"]
