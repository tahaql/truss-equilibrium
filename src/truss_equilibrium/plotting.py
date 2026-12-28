"""Shared plotting for the CLI and desktop interface."""
import numpy as np


def draw(fig, model, solution):
    fig.clear()
    nodes = {k: np.asarray(v, dtype=float) for k, v in model["nodes"].items()}
    dim = len(next(iter(nodes.values())))
    ax = fig.add_subplot(111, projection="3d" if dim == 3 else None)
    all_points = np.array(list(nodes.values()))
    force_scale = max(float(np.max(np.abs(solution.member_forces))), 1.0)
    for (a, b), force in zip(solution.members, solution.member_forces):
        points = np.array([nodes[a], nodes[b]])
        color = "firebrick" if force > 1e-8*force_scale else (
            "royalblue" if force < -1e-8*force_scale else "gray")
        ax.plot(*points.T, color=color, linewidth=2.5)
        ax.text(*points.mean(axis=0), f"{force:.1f} N", fontsize=8)
    for name, point in nodes.items():
        ax.scatter(*point, color="black", s=18)
        ax.text(*point, f" {name}", fontsize=9)
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    if dim == 3:
        ax.set_zlabel("Z [m]")
        span = np.maximum(np.ptp(all_points, axis=0), 0.1)
        ax.set_box_aspect(span)
    else:
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.15)
    ax.set_title("Member axial force | red: tension · blue: compression")
    return ax
