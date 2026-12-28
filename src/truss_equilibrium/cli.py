"""Solve a JSON truss model and optionally export a figure."""
import argparse
import json
from pathlib import Path
from .solver import solve, TrussError


def format_result(result):
    return {"members": [{"nodes": list(pair), "force_N": float(force)}
                        for pair, force in zip(result.members, result.member_forces)],
            "reactions_N": {k: v.tolist() for k, v in result.reactions.items()},
            "equilibrium_residual_N": result.residual_norm,
            "matrix_condition_number": result.condition_number}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Input JSON file")
    parser.add_argument("--plot", type=Path, help="Save a PNG or PDF figure")
    parser.add_argument("--output", type=Path, help="Save result JSON")
    args = parser.parse_args()
    try:
        model = json.loads(args.model.read_text())
        result = solve(model)
    except (OSError, ValueError, TrussError) as exc:
        parser.error(str(exc))
    output = json.dumps(format_result(result), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n")
    else:
        print(output)
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .plotting import draw
        fig = plt.figure(figsize=(8, 6), layout="constrained")
        draw(fig, model, result)
        args.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main()
