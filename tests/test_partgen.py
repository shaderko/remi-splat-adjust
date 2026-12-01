import unittest

import numpy as np
import torch

from remi_adjust.partdata import LAYERS, make_example
from remi_adjust.partgen import PartGenerator, generate, prepare


class PartGeneratorTests(unittest.TestCase):
    def test_synthetic_example_has_finite_layered_targets(self):
        e = make_example(100, resolution=96)
        self.assertIsNotNone(e)
        self.assertEqual(e["image"].shape, (8, 64, 64))
        self.assertEqual(e["target"].shape, (LAYERS, 6, 64, 64))
        self.assertEqual(e["exist"].shape, (1, 64, 64))
        self.assertTrue(np.isfinite(e["image"]).all())
        self.assertTrue(np.isfinite(e["target"]).all())
        self.assertGreater(e["exist"].sum(), 8)

    def test_model_outputs_one_existence_map_and_layers(self):
        model = PartGenerator(layers=3, width=16)
        out = model(torch.zeros(2, 8, 64, 64))
        self.assertEqual(out["exist"].shape, (2, 1, 64, 64))
        self.assertEqual(out["layers"].shape, (2, 3, 6, 64, 64))
        self.assertTrue(torch.isfinite(out["layers"]).all())

    def test_empty_mask_is_a_noop(self):
        e = make_example(101, resolution=96)
        source = {"positions": np.zeros((1, 3), np.float32), "scales": np.ones((1, 3), np.float32),
                  "rotations": np.array([[1, 0, 0, 0]], np.float32), "opacities": np.ones(1, np.float32),
                  "sh_dc": np.zeros((1, 3), np.float32)}
        self.assertIsNone(prepare(source, e["camera"], e["before"], e["guide"], np.zeros_like(e["mask"])))
        out, report = generate(PartGenerator(layers=3, width=16), None, source)
        self.assertIs(out, source)
        self.assertEqual(report, [])


if __name__ == "__main__":
    unittest.main()
