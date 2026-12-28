# Truss Equilibrium

A Python toolkit for solving statically determinate 2D and 3D pin-jointed
trusses by assembling joint equilibrium equations. It includes a command-line
solver, a desktop model editor, example models and analytical tests.

![Triangle result](results/triangle.png)

![Tetrahedron result](results/tetrahedron.png)

## Run

Python 3.10+ and a working Tk installation are needed for the desktop editor.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
truss-solve examples/triangle.json
truss-solve examples/tetrahedron.json --plot results/tetrahedron.png --output results/tetrahedron.json
truss-gui
python -m unittest discover -s tests -v
```

On Windows activate the environment using `.venv\\Scripts\\Activate.ps1`.
The CLI and tests do not require a graphical display.

## Model format

Models are JSON files. Coordinates are in metres and forces in newtons.
Each support flag constrains translation along the corresponding global axis.

```json
{
  "nodes": {"A": [0, 0], "B": [2, 0], "C": [1, 1]},
  "members": [["A", "B"], ["A", "C"], ["B", "C"]],
  "supports": {"A": [1, 1], "B": [0, 1]},
  "loads": {"C": [0, -500]}
}
```

Use three coordinates and three flags for 3D. Positive member force is tension,
negative force is compression. Loads and reactions are in global coordinates.

## Engineering scope

The solver assumes straight, two-force members, ideal pins, small displacement
and static loading at joints. It solves only systems with a unique equilibrium
solution. Rank-deficient systems are rejected even when a least-squares
solution exists. The model does not calculate displacement, stress, buckling
or design capacity. Indeterminate structures require a stiffness formulation.

## Project history

The original course scripts are preserved in [originals](originals/).
The maintained package uses a shared 2D/3D solver, explicit rank checks,
a JSON interface and automated tests. The original scripts are retained for
reference and are not the supported solver.

## فارسی

این پروژه از تمرین درس استاتیک به یک حل‌گر مشترک خرپای دوبعدی و سه‌بعدی
تبدیل شده است. راهنمای مدل، طراحی و محدودیت‌ها در
[مستندات فارسی](docs/ENGINEERING_FA.md) آمده است.

## Robot frame load cases

The load-envelope command evaluates independent static load cases on the
same geometry and reports each member's minimum and maximum axial force
with the governing case names.

```sh
truss-envelope examples/robot_frame_cases.json
python tests/gui_smoke.py
```

The GUI also accepts models with a `load_cases` mapping. The example uses
illustrative equivalent static loads. Dynamic loads must be derived separately.
The GUI smoke test requires a desktop display.
