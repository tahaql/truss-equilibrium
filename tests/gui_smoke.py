"""Interactive-display smoke test. Run with python tests/gui_smoke.py."""
import json
from pathlib import Path
import tkinter as tk
from truss_equilibrium.gui import build_window

ROOT = Path(__file__).resolve().parents[1]


def main():
    root, editor, result_text, fig, button = build_window()
    try:
        root.update()
        for filename, dimension in [("triangle.json", 2), ("tetrahedron.json", 3),
                                    ("robot_frame_cases.json", 2)]:
            model = json.loads((ROOT / "examples" / filename).read_text())
            editor.delete("1.0", tk.END)
            editor.insert("1.0", json.dumps(model))
            button.invoke()
            root.update()
            output = json.loads(result_text.get("1.0", tk.END))
            assert "members" in output
            assert len(fig.axes) == 1
            assert (fig.axes[0].name == "3d") == (dimension == 3)
            if "load_cases" in model:
                assert len(output["cases"]) == len(model["load_cases"])
            else:
                assert output["equilibrium_residual_N"] < 1e-8
            print(f"PASS GUI {filename}", flush=True)
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
