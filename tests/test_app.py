import unittest
import numpy as np
from fastapi.testclient import TestClient

from app import app
from features import FEATURE_DIM, extract_features_batch, extract_features_single


class TestSignFeatures(unittest.TestCase):
    def test_translation_and_scale_invariance(self):
        rng = np.random.default_rng(7)
        hand = rng.normal(size=(21, 3)).astype(np.float32)
        f_orig = extract_features_single(hand, handedness="Right")
        f_shifted = extract_features_single(hand + np.array([10.0, -5.0, 2.0]), handedness="Right")
        f_scaled = extract_features_single(hand * 3.5, handedness="Right")
        self.assertEqual(f_orig.shape, (FEATURE_DIM,))
        np.testing.assert_allclose(f_orig, f_shifted, atol=1e-4)
        np.testing.assert_allclose(f_orig, f_scaled, atol=1e-4)

    def test_handedness_mirror_invariance(self):
        rng = np.random.default_rng(11)
        right = rng.normal(size=(21, 3)).astype(np.float32)
        left = right.copy()
        left[:, 0] *= -1.0
        f_r = extract_features_single(right, handedness="Right")
        f_l = extract_features_single(left, handedness="Left")
        np.testing.assert_allclose(f_r, f_l, atol=1e-4)

    def test_batch_extraction_shape(self):
        batch = np.random.randn(8, 21, 3).astype(np.float32)
        out = extract_features_batch(batch)
        self.assertEqual(out.shape, (8, FEATURE_DIM))


class TestEsharaAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_health_and_metadata(self):
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        data = h.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["num_classes"], 32)
        self.assertGreater(data["test_accuracy"], 0.80)

        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/classes").status_code, 200)
        self.assertEqual(self.client.get("/metrics").status_code, 200)

    def test_predict_on_real_held_out_samples(self):
        samples = self.client.get("/samples").json()
        self.assertEqual(len(samples), 32)
        s0 = samples[0]
        res = self.client.post(
            "/predict",
            json={"landmarks": s0["landmarks"], "handedness": s0["handedness"], "top_k": 3},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(len(body["top_k"]), 3)
        self.assertEqual(body["prediction"]["id"], s0["id"])

    def test_predict_batch(self):
        samples = self.client.get("/samples").json()[:5]
        frames = [{"landmarks": s["landmarks"], "handedness": s["handedness"]} for s in samples]
        res = self.client.post("/predict/batch", json={"frames": frames})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["count"], 5)


if __name__ == "__main__":
    unittest.main()
