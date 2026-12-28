"""Desktop JSON editor for truss analysis."""
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from .solver import solve
from .cli import format_result
from .plotting import draw
from .envelope import analyze_envelope

EXAMPLE = {
    "nodes": {"A": [0, 0], "B": [2, 0], "C": [1, 1]},
    "members": [["A", "B"], ["A", "C"], ["B", "C"]],
    "supports": {"A": [1, 1], "B": [0, 1]},
    "loads": {"C": [0, -500]},
}


def build_window():
    root = tk.Tk()
    root.title("Truss equilibrium")
    root.geometry("1100x720")
    panel = ttk.Panedwindow(root, orient=tk.HORIZONTAL)
    panel.pack(fill=tk.BOTH, expand=True)
    left, right = ttk.Frame(panel, padding=8), ttk.Frame(panel, padding=8)
    panel.add(left, weight=1)
    panel.add(right, weight=2)
    ttk.Label(left, text="Model JSON · coordinates in m, forces in N").pack(anchor="w")
    editor = tk.Text(left, width=48, height=20, undo=True)
    editor.pack(fill=tk.BOTH, expand=True)
    editor.insert("1.0", json.dumps(EXAMPLE, indent=2))
    buttons = ttk.Frame(left)
    buttons.pack(fill=tk.X, pady=5)
    result_text = tk.Text(left, height=10, width=48)
    result_text.pack(fill=tk.BOTH, expand=True)
    fig = Figure(figsize=(6, 5), layout="constrained")
    canvas = FigureCanvasTkAgg(fig, master=right)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def load():
        path = filedialog.askopenfilename(filetypes=[("JSON models", "*.json")])
        if path:
            try:
                with open(path, encoding="utf-8") as stream:
                    text = stream.read()
                editor.delete("1.0", tk.END)
                editor.insert("1.0", text)
            except OSError as exc:
                messagebox.showerror("Open model", str(exc))

    def calculate():
        try:
            model = json.loads(editor.get("1.0", tk.END))
            if "load_cases" in model:
                output = analyze_envelope(model)
                case = output["largest_absolute_force_case"]
                plot_model = {**model, "loads": model["load_cases"][case]}
                result = solve(plot_model)
            else:
                result = solve(model)
                plot_model = model
                output = format_result(result)
            draw(fig, plot_model, result)
            if "load_cases" in model:
                fig.axes[0].set_title(f"Peak force case: {case}")
            canvas.draw()
            result_text.delete("1.0", tk.END)
            result_text.insert("1.0", json.dumps(output, indent=2))
        except (ValueError, KeyError, TypeError) as exc:
            messagebox.showerror("Model error", str(exc))

    ttk.Button(buttons, text="Open JSON", command=load).pack(side=tk.LEFT)
    solve_button = ttk.Button(buttons, text="Solve and plot", command=calculate)
    solve_button.pack(side=tk.LEFT, padx=6)
    calculate()
    return root, editor, result_text, fig, solve_button


def main():
    root, *_ = build_window()
    root.mainloop()


if __name__ == "__main__":
    main()
