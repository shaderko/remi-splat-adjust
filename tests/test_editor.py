import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from remi_adjust.data import WIDTHS, lattice, load_archive, prepare, save_archive
from remi_adjust.infer import apply_prediction, edit
from remi_adjust.model import Editor, collate, loss_fn
from remi_adjust.pairs import labeled
from remi_adjust.synthetic import scene, training_example


class EditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.fixture = scene(3841, kind="mixed")

    def test_remi_format_is_lossless_and_never_overwrites(self):
        source = self.fixture["source"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "splats.npz"
            save_archive(path, source)
            saved = load_archive(path)
            for key in WIDTHS:
                self.assertEqual(source[key].tobytes(), saved[key].tobytes())
            with self.assertRaises(FileExistsError):
                save_archive(path, source)

    def test_supervised_steps_have_gradients_for_all_three_heads(self):
        b = collate([training_example(i, 12) for i in range(5)], "cpu")
        model = Editor()
        loss = loss_fn(model(b), b)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for layer in (model.action[-1], model.birth):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertTrue((layer.weight.grad.flatten(1).abs().sum(dim=-1) > 0)[:3].all())

    def test_frozen_prior_warm_start_initially_matches_base(self):
        examples = [training_example(i, 12) for i in range(2)]
        for e in examples:
            e["image_prior"] = np.full((2, 1280, 3, 3), .25, dtype=np.float16)
        b = collate(examples, "cpu")
        plain, conditioned = Editor(), Editor(prior_tag={"kind": "fixture"})
        conditioned.load_state_dict(plain.state_dict(), strict=False)
        with torch.no_grad():
            for key, value in plain(b).items():
                self.assertTrue(torch.equal(value, conditioned(b)[key]))

    def test_off_mask_image_drift_is_an_exact_noop(self):
        s = self.fixture
        guide = 1 - s["before"]
        guide[s["mask"]] = s["before"][s["mask"]]
        output, report = edit(Editor(), s["source"], s["camera"], s["patch"], s["before"], guide, s["mask"])
        self.assertTrue(all(not ids for ids in report.values()))
        for key in WIDTHS:
            self.assertEqual(s["source"][key].tobytes(), output[key].tobytes())

    def test_bad_predictions_cannot_delete_protected_rows_or_birth_outside(self):
        s = self.fixture
        camera, patch, mask, source = s["camera"], s["patch"], s["mask"], s["source"]
        e = prepare(source, camera, patch, s["before"], s["guide"], mask, 12)
        self.assertTrue(e["p_allowed"].any() and (~e["p_allowed"]).any())
        scores = torch.zeros(1, len(e["ids"]), 3)
        scores[..., 2] = 100  # Force deletes everywhere, even outside the mask.
        e_new = np.zeros((1, 12**3, 14), dtype=np.float32)
        e_new[0, :, :3] = lattice(12)
        e_new[0, :, 3:6] = -3
        e_new[0, :, 6] = 1
        e_new[0, :, 10:] = .5
        out = {"action": scores, "update": torch.from_numpy(e["points"][None]),
               "birth": torch.full((1, 12**3), 100.), "new": torch.from_numpy(e_new)}
        edited, report = apply_prediction(source, camera, patch, mask, e, out, max_new=5)
        self.assertEqual(report["deleted_ids"], e["ids"][e["p_allowed"]].tolist())
        self.assertEqual(len(report["new_cells"]), 5)
        self.assertTrue(e["g_allowed"][report["new_cells"]].all())
        keep = np.ones(len(source["positions"]), dtype=bool)
        keep[report["deleted_ids"]] = False
        for key in WIDTHS:
            self.assertEqual(source[key][keep].tobytes(), edited[key][:keep.sum()].tobytes())

    def test_out_of_patch_update_is_rejected(self):
        s = self.fixture
        camera, patch, mask, source = s["camera"], s["patch"], s["mask"], s["source"]
        e = prepare(source, camera, patch, s["before"], s["guide"], mask, 12)
        b = collate([e], "cpu")
        with torch.no_grad():
            out = Editor()(b)
        out["action"][..., 1] = 100
        out["update"][..., :3] = 1.01
        output, report = apply_prediction(source, camera, patch, mask, e, out, max_new=0)
        self.assertEqual(report["updated_ids"], [])
        self.assertTrue(np.array_equal(output["positions"], source["positions"]))

    def test_labeled_pairs_reject_inconsistent_ids(self):
        s = self.fixture
        with self.assertRaisesRegex(ValueError, "unique and in range"):
            labeled(s["source"], s["reference"], s["camera"], s["patch"], s["before"], s["guide"],
                    s["mask"], 12, [[0, 1]], [0], [])


if __name__ == "__main__":
    unittest.main()
