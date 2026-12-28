"""Joint equilibrium for statically determinate, ideal pin-jointed trusses."""
from dataclasses import dataclass
import numpy as np


class TrussError(ValueError):
    """Invalid geometry or a system without a unique equilibrium solution."""


@dataclass
class Solution:
    members: list
    member_forces: np.ndarray
    reactions: dict
    residual_norm: float
    condition_number: float


def solve(model):
    """Solve A u = -f. Positive member force denotes tension.

    Input is a dict with nodes, members, supports and loads. Supports are
    per-axis 0/1 flags. Only uniquely solvable determinate systems are accepted.
    """
    try:
        raw_nodes = model["nodes"]
        members = model["members"]
        supports = model["supports"]
        loads = model.get("loads", {})
    except (KeyError, TypeError) as exc:
        raise TrussError("Expected nodes, members, supports and optional loads") from exc
    if not isinstance(raw_nodes, dict) or not raw_nodes:
        raise TrussError("At least one named node is required")
    try:
        nodes = {name: np.asarray(coord, dtype=float) for name, coord in raw_nodes.items()}
    except (TypeError, ValueError) as exc:
        raise TrussError("Coordinates must be numeric") from exc
    if not all(isinstance(n, str) and n for n in nodes):
        raise TrussError("Node names must be nonempty strings")
    dim = next(iter(nodes.values())).size
    if dim not in (2, 3) or any(v.shape != (dim,) or not np.all(np.isfinite(v)) for v in nodes.values()):
        raise TrussError("All nodes must have two or three finite coordinates")
    if not isinstance(members, list) or not members:
        raise TrussError("At least one member is required")
    if not isinstance(supports, dict) or not isinstance(loads, dict):
        raise TrussError("Supports and loads must be mappings")
    names = list(nodes)
    index = {name: i for i, name in enumerate(names)}
    pairs = []
    seen = set()
    for pair in members:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise TrussError("Each member must contain two node names")
        a, b = pair
        if not isinstance(a, str) or not isinstance(b, str) or a not in nodes or b not in nodes:
            raise TrussError(f"Unknown member endpoint: {pair}")
        key = frozenset((a, b))
        if a == b or key in seen:
            raise TrussError(f"Duplicate or self member: {pair}")
        seen.add(key)
        pairs.append((a, b))
    reactions = []
    for node, flags in supports.items():
        if node not in nodes or not isinstance(flags, (list, tuple)) or len(flags) != dim:
            raise TrussError(f"Invalid support: {node}")
        if any(f not in (0, 1) for f in flags):
            raise TrussError(f"Support flags must be 0 or 1: {node}")
        reactions.extend((node, axis) for axis, flag in enumerate(flags) if flag)
    A = np.zeros((dim*len(nodes), len(pairs)+len(reactions)))
    f = np.zeros(dim*len(nodes))
    for node, force in loads.items():
        if node not in nodes:
            raise TrussError(f"Unknown load node: {node}")
        try:
            v = np.asarray(force, dtype=float)
        except (ValueError, TypeError) as exc:
            raise TrussError(f"Invalid load: {node}") from exc
        if v.shape != (dim,) or not np.all(np.isfinite(v)):
            raise TrussError(f"Invalid load: {node}")
        i = dim*index[node]
        f[i:i+dim] += v
    for col, (a, b) in enumerate(pairs):
        delta = nodes[b]-nodes[a]
        length = np.linalg.norm(delta)
        if length == 0:
            raise TrussError(f"Zero-length member: {a}-{b}")
        direction = delta/length
        ia, ib = dim*index[a], dim*index[b]
        A[ia:ia+dim, col] = direction
        A[ib:ib+dim, col] = -direction
    for col, (node, axis) in enumerate(reactions, start=len(pairs)):
        A[dim*index[node]+axis, col] = 1
    rank = np.linalg.matrix_rank(A)
    mechanisms = A.shape[0]-rank
    redundancies = A.shape[1]-rank
    if mechanisms or redundancies:
        raise TrussError(f"Not determinate: mechanism modes={mechanisms}, "
                         f"redundant force modes={redundancies}. "
                         "Check geometry, members and supports.")
    u = np.linalg.solve(A, -f)
    reaction_vectors = {node: np.zeros(dim) for node in supports}
    for value, (node, axis) in zip(u[len(pairs):], reactions):
        reaction_vectors[node][axis] = value
    return Solution(pairs, u[:len(pairs)], reaction_vectors,
                    float(np.linalg.norm(A@u+f)), float(np.linalg.cond(A)))
