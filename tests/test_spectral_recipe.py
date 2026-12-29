"""Check the training graph and evaluation panel without the speech corpus."""

import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "waveform"


class SpectralRecipeTests(unittest.TestCase):
    def test_training_dependencies(self):
        recipe = json.loads((ROOT / "recipe.json").read_text())
        built = set()
        for dest, step in recipe.items():
            self.assertTrue(Path(dest).is_relative_to("runs/spectral"))
            if "module" in step:
                self.assertIsNotNone(importlib.util.find_spec(step["module"]))
                args = step["args"]
                self.assertEqual(Path(dest).parent, Path(args["out"]))
                if args["init"]:
                    self.assertIn(args["init"], built)
            else:
                self.assertTrue(set(step["inputs"]) <= built)
                self.assertEqual(len(step["coeff"]), len(step["inputs"]))
                self.assertAlmostEqual(sum(step["coeff"]), 1)
            built.add(dest)
        self.assertEqual(list(recipe)[-1], "runs/spectral/final.pt")

    def test_panel_sizes_and_overlap(self):
        panels = json.loads((ROOT / "panels.json").read_text())
        seen = set()
        for name, count in [("dev", 40), ("select", 60), ("reserve", 200)]:
            ids = panels[name]
            self.assertEqual(len(ids), count)
            self.assertEqual(len(set(ids)), count)
            self.assertTrue(seen.isdisjoint(ids))
            seen.update(ids)
