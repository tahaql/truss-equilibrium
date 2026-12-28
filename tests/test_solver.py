import json
from pathlib import Path
import unittest
import numpy as np
from truss_equilibrium import solve, TrussError

ROOT = Path(__file__).resolve().parents[1]


def example(name):
    return json.loads((ROOT / "examples" / name).read_text())


class EquilibriumTests(unittest.TestCase):
    def test_triangle_analytic(self):
        r = solve(example("triangle.json"))
        np.testing.assert_allclose(r.member_forces, [250, -250*np.sqrt(2), -250*np.sqrt(2)], atol=1e-9)
        np.testing.assert_allclose(r.reactions["A"], [0, 250], atol=1e-9)
        np.testing.assert_allclose(r.reactions["B"], [0, 250], atol=1e-9)
        self.assertLess(r.residual_norm, 1e-9)

    def test_tetrahedron_vertical_load(self):
        model = example("tetrahedron.json")
        model["loads"] = {"D": [0, 0, -1000]}
        r = solve(model)
        np.testing.assert_allclose(r.member_forces, [0, 0, 0, -1000, 0, 0], atol=1e-9)
        np.testing.assert_allclose(r.reactions["A"], [0, 0, 1000], atol=1e-9)

    def test_tetrahedron_global_balance(self):
        model = example("tetrahedron.json")
        r = solve(model)
        total = sum(r.reactions.values()) + np.sum(list(model["loads"].values()), axis=0)
        np.testing.assert_allclose(total, [0, 0, 0], atol=1e-9)
        self.assertLess(r.residual_norm, 1e-9)

    def test_mechanism_and_redundancy_rejected(self):
        model = example("triangle.json")
        model["supports"]["B"] = [0, 0]
        with self.assertRaises(TrussError):
            solve(model)
        model["supports"]["B"] = [1, 1]
        with self.assertRaises(TrussError):
            solve(model)

    def test_duplicate_and_zero_length_rejected(self):
        model = example("triangle.json")
        model["members"].append(["B", "A"])
        with self.assertRaises(TrussError):
            solve(model)
        model = example("triangle.json")
        model["nodes"]["C"] = [0, 0]
        with self.assertRaises(TrussError):
            solve(model)

    def test_unknown_load_and_invalid_coordinates(self):
        model = example("triangle.json")
        model["loads"]["missing"] = [1, 2]
        with self.assertRaises(TrussError):
            solve(model)
        model = example("triangle.json")
        model["nodes"]["C"] = [float("nan"), 1]
        with self.assertRaises(TrussError):
            solve(model)


if __name__ == "__main__":
    unittest.main()
