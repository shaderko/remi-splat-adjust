import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from remi_adjust.data import read_view
from remi_adjust.server import SESSIONS, create_app
from remi_adjust.splat_io import archive_camera, web_view

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "examples/idol-patch-pilot/mushroom-source.npz"
VIEW = ROOT / "examples/idol-patch-pilot/view.json"
GUIDE = ROOT / "examples/new-part-pilot/flux-knob-80.png"


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app())
        cls.camera, _ = read_view(VIEW)

    def test_browser_camera_round_trip(self):
        view = web_view(self.camera)
        projection = np.array([[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        recovered = archive_camera(view.T.flatten(), projection.flatten(), self.camera.width, self.camera.height)
        self.assertTrue(np.allclose(recovered.world_to_camera, self.camera.world_to_camera, atol=1e-6))

    def test_upload_render_and_apply(self):
        with SOURCE.open("rb") as stream:
            response = self.client.post("/api/upload/splat", files={"file": ("source.npz", stream, "application/octet-stream")})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        sid = data["session"]
        self.assertEqual(data["source_count"], 32192)
        self.assertEqual(self.client.get(data["points_url"]).status_code, 200)
        self.assertGreater(len(self.client.get(data["points_bin"]).content), 1000)

        view = web_view(self.camera)
        projection = np.array([[2 * self.camera.K[0, 0] / self.camera.width, 0, 0, 0],
                             [0, 2 * self.camera.K[1, 1] / self.camera.height, 0, 0],
                             [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
        response = self.client.post(f"/api/session/{sid}/render", json={
            "view": view.T.flatten().tolist(), "projection": projection.flatten().tolist(),
            "width": self.camera.width, "height": self.camera.height})
        self.assertEqual(response.status_code, 200)
        self.assertIsNotNone(response.json()["render_url"])

        # The UI normally receives this path from the FLUX endpoint.
        SESSIONS[sid]["guide"] = GUIDE
        response = self.client.post(f"/api/session/{sid}/apply", json={})
        self.assertEqual(response.status_code, 200)
        self.assertGreater(response.json()["added"], 100)
        self.assertIsNotNone(response.json()["edited_url"])


if __name__ == "__main__":
    unittest.main()
