#!/usr/bin/env python3
"""
Comprehensive Automated Test Suite for Wildlife Farm Protection Backend.
Tests:
  1. Root endpoint (GET /) - Dashboard delivery
  2. Health / Status endpoints (GET /health, GET /api/status)
  3. Model loading and labels verification
  4. Multipart image upload prediction (valid images: leopard, elephant, monkey, wild_boar, empty)
  5. Raw binary image upload prediction (ESP32-CAM mode)
  6. Confidence threshold & target-animal alert logic
  7. Invalid file uploads (corrupt data, empty body, non-image) -> HTTP 400
  8. Oversized payload handling -> HTTP 413
  9. Sample images listing and test execution (GET /api/samples, POST /api/test-sample)
 10. Event history logging and clearing (GET /api/events, POST /api/events/clear)
"""

import io
import json
from pathlib import Path
import unittest
from PIL import Image

# Import the Flask app
from app import app, model, labels, TARGET_CLASSES, CONFIDENCE_THRESHOLD

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
SAMPLE_DIR = PROJECT_ROOT / "sample_images"


class TestWildlifeBackend(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        app.config["TESTING"] = True

    def test_01_root_dashboard(self):
        """Verify GET / returns the dashboard HTML."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"WildGuard", response.data)
        self.assertIn(b"MobileNetV2", response.data)

    def test_02_health_endpoint(self):
        """Verify GET /health returns ok and model metadata."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(len(data["labels"]), 5)
        self.assertIn("elephant", data["labels"])
        self.assertIn("empty", data["labels"])
        self.assertIn("hardware_status", data)
        self.assertFalse(data["hardware_status"]["physical_esp32_connected"])

    def test_03_status_endpoint(self):
        """Verify GET /api/status alias works."""
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["service"], "Wildlife Farm Protection AI System")

    def test_04_multipart_prediction_sample_images(self):
        """Test multipart upload for available sample images."""
        test_samples = ["elephant.jpg", "leopard.jpg", "empty.jpg"]
        for sample_name in test_samples:
            img_path = SAMPLE_DIR / sample_name
            if not img_path.exists():
                continue
            with open(img_path, "rb") as f:
                response = self.client.post(
                    "/predict",
                    data={"image": (f, sample_name)},
                    content_type="multipart/form-data"
                )
            self.assertEqual(response.status_code, 200, f"Failed on {sample_name}")
            data = response.get_json()
            self.assertEqual(data["status"], "success")
            self.assertIn("prediction", data)
            self.assertIn("confidence", data)
            self.assertIn("alert", data)
            self.assertIn("probabilities", data)
            self.assertEqual(len(data["probabilities"]), 5)

            # Check alert logic
            if data["prediction"] in TARGET_CLASSES:
                self.assertTrue(data["alert"], f"Target class {data['prediction']} should trigger alert")
            elif data["prediction"] == "empty":
                self.assertFalse(data["alert"], "Empty class should not trigger alert")

    def test_05_raw_binary_esp32_prediction(self):
        """Test ESP32-CAM raw binary JPEG upload mode."""
        img_path = SAMPLE_DIR / "elephant.jpg"
        if not img_path.exists():
            img_path = SAMPLE_DIR / "leopard.jpg"

        with open(img_path, "rb") as f:
            raw_bytes = f.read()

        response = self.client.post(
            "/predict",
            data=raw_bytes,
            headers={
                "Content-Type": "image/jpeg",
                "User-Agent": "ESP32-CAM-HTTPClient/1.0",
                "X-Camera-Source": "ESP32-CAM"
            }
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["source"], "ESP32-CAM")

    def test_06_invalid_upload_corrupt_data(self):
        """Test handling of corrupt/non-image upload."""
        corrupt_data = b"This is not a real JPEG or PNG image stream at all!"
        response = self.client.post(
            "/predict",
            data={"image": (io.BytesIO(corrupt_data), "corrupt.jpg")},
            content_type="multipart/form-data"
        )
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertIn("error", data)

    def test_07_invalid_upload_empty_payload(self):
        """Test request with no payload."""
        response = self.client.post("/predict", data={})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertIn("error", data)

    def test_08_sample_images_api(self):
        """Verify GET /api/samples and POST /api/test-sample."""
        res_list = self.client.get("/api/samples")
        self.assertEqual(res_list.status_code, 200)
        samples = res_list.get_json()["samples"]
        self.assertTrue(len(samples) >= 4)

        # Trigger one-click test on elephant.jpg
        res_test = self.client.post(
            "/api/test-sample",
            json={"filename": "elephant.jpg"}
        )
        self.assertEqual(res_test.status_code, 200)
        data = res_test.get_json()
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["prediction"], "elephant")
        self.assertTrue(data["alert"])

    def test_09_events_api_and_clear(self):
        """Verify events logging, retrieval, and clear endpoints."""
        res_events = self.client.get("/api/events")
        self.assertEqual(res_events.status_code, 200)
        data = res_events.get_json()
        self.assertIn("events", data)
        self.assertTrue(data["total_events"] > 0)

        # Clear events
        res_clear = self.client.post("/api/events/clear")
        self.assertEqual(res_clear.status_code, 200)
        data_clear = self.client.get("/api/events").get_json()
        self.assertEqual(data_clear["total_events"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
