import unittest

import numpy as np
import torch

from remi_adjust.data import WIDTHS
from remi_adjust.idol_repair import (
    ProposalAdapter,
    compose,
    footprint,
    prepare,
    repair,
    select_rows,
)
from remi_adjust.synthetic import scene


class IdolRepairTests(unittest.TestCase):
    def setUp(self):
        self.ex = scene(73, kind="add")
        reference = self.ex["reference"]
        proposals = select_rows(reference, slice(self.ex["base"], None))
        n = len(proposals["positions"])
        self.bank = (proposals, 1, proposals["positions"], np.ones((n, 8), dtype=np.float32))

    def test_selects_independent_groups_and_retains_source_rows_byte_for_byte(self):
        s = self.ex
        cand = prepare(s["source"], *self.bank, s["camera"], s["patch"], s["before"], s["guide"], s["mask"])
        self.assertIsNotNone(cand)
        output, ids = compose(s["source"], cand, np.ones(len(cand.groups)), .65, 2)
        n = len(s["source"]["positions"])
        self.assertEqual(len(ids), 2)
        self.assertEqual(len(output["positions"]), n + 2)
        self.assertTrue(footprint(output["positions"][n:], s["camera"], s["patch"], s["mask"]).all())
        for key in WIDTHS:
            self.assertEqual(output[key][:n].tobytes(), s["source"][key].tobytes())

    def test_mask_and_noop_cannot_spawn_gaussians(self):
        s = self.ex
        model = ProposalAdapter(26, 8)
        with torch.no_grad():
            model.head[-1].bias.fill_(100.)
        after = np.where(s["mask"][..., None], s["before"], 1 - s["before"])
        output, ids = repair(model, s["source"], self.bank, s["camera"], s["patch"], s["before"], after,
                             s["mask"], .65, 2)
        self.assertEqual(ids, [])
        self.assertIs(output, s["source"])


if __name__ == "__main__":
    unittest.main()
