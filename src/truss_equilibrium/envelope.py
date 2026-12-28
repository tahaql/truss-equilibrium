"""Evaluate independent static load cases on one truss."""
import argparse
import json
from pathlib import Path
import numpy as np
from .solver import solve, TrussError
from .cli import format_result


def analyze_envelope(model):
    """Return per-member extrema and governing case names.

    Each case replaces the model's loads. Cases are independent, not additive.
    """
    if not isinstance(model, dict) or not isinstance(model.get("load_cases"), dict):
        raise TrussError("Expected a nonempty load_cases mapping")
    cases = model["load_cases"]
    if not cases:
        raise TrussError("At least one load case is required")
    solutions = {}
    for name, loads in cases.items():
        if not isinstance(name, str) or not name or not isinstance(loads, dict):
            raise TrussError("Each case needs a name and a load mapping")
        try:
            solutions[name] = solve({**model, "loads": loads})
        except TrussError as exc:
            raise TrussError(f"Case {name}: {exc}") from exc
    names = list(solutions)
    forces = np.array([solutions[name].member_forces for name in names])
    members = solutions[names[0]].members
    bounds = []
    for i, pair in enumerate(members):
        low, high = int(np.argmin(forces[:, i])), int(np.argmax(forces[:, i]))
        bounds.append({"nodes": list(pair), "min_N": float(forces[low, i]),
                       "min_case": names[low], "max_N": float(forces[high, i]),
                       "max_case": names[high]})
    governing = names[int(np.unravel_index(np.argmax(abs(forces)), forces.shape)[0])]
    return {"members": bounds, "largest_absolute_force_case": governing,
            "cases": {name: format_result(sol) for name, sol in solutions.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = analyze_envelope(json.loads(args.model.read_text()))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    content = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n")
    else:
        print(content)


if __name__ == "__main__":
    main()
