import json
from pathlib import Path
import unittest
from truss_equilibrium.envelope import analyze_envelope
from truss_equilibrium import TrussError

ROOT = Path(__file__).resolve().parents[1]


class EnvelopeTests(unittest.TestCase):
    def test_symmetric_cases_swap_diagonal_extrema(self):
        model = json.loads((ROOT / "examples/robot_frame_cases.json").read_text())
        result = analyze_envelope(model)
        left, right = result["members"][1:]
        self.assertAlmostEqual(left["min_N"], right["min_N"])
        self.assertAlmostEqual(left["max_N"], right["max_N"])
        self.assertNotEqual(left["min_case"], right["min_case"])
        self.assertEqual(len(result["cases"]), 3)

    def test_empty_and_invalid_cases_rejected(self):
        model = json.loads((ROOT / "examples/robot_frame_cases.json").read_text())
        model["load_cases"] = {}
        with self.assertRaises(TrussError):
            analyze_envelope(model)
        model["load_cases"] = {"bad": {"missing": [1, 2]}}
        with self.assertRaisesRegex(TrussError, "Case bad"):
            analyze_envelope(model)


if __name__ == "__main__":
    unittest.main()
