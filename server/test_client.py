#!/usr/bin/env python3
"""
CLI Test Client for Wildlife Farm Protection API.
Supports testing:
  - Single image multipart upload
  - ESP32-CAM raw binary simulation
  - Batch evaluation across all sample images
  - Server health/status check
"""

import argparse
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
SAMPLE_DIR = PROJECT_ROOT / "sample_images"


def test_health(url):
    print(f"\n--- Checking Server Health ({url}) ---")
    try:
        r = requests.get(url, timeout=5)
        print(f"Status Code: {r.status_code}")
        print(json.dumps(r.json(), indent=2))
        return r.status_code == 200
    except Exception as e:
        print(f"Health check failed: {e}")
        return False


def test_predict(image_path, url, raw_binary=False):
    path = Path(image_path)
    if not path.is_file():
        print(f"Error: File not found: {path}")
        return False

    mode = "Raw Binary (ESP32-CAM mode)" if raw_binary else "Multipart Form (Dashboard mode)"
    print(f"\n--- Testing Prediction: {path.name} [{mode}] ---")
    try:
        if raw_binary:
            headers = {
                "Content-Type": "image/jpeg",
                "User-Agent": "ESP32-CAM-HTTPClient/1.0",
                "X-Camera-Source": "ESP32-CAM"
            }
            with path.open("rb") as f:
                r = requests.post(url, data=f.read(), headers=headers, timeout=15)
        else:
            with path.open("rb") as f:
                r = requests.post(url, files={"image": (path.name, f, "image/jpeg")}, timeout=15)

        print(f"HTTP Status: {r.status_code}")
        try:
            res = r.json()
            print(json.dumps(res, indent=2))
            return r.status_code == 200
        except ValueError:
            print(r.text)
            return False
    except Exception as e:
        print(f"Prediction request failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Wildlife Farm Protection API Tester")
    parser.add_argument("image", nargs="?", default=None, help="Path to image file to test")
    parser.add_argument("--url", default="http://127.0.0.1:5000/predict", help="Prediction endpoint")
    parser.add_argument("--health-url", default="http://127.0.0.1:5000/health", help="Health endpoint")
    parser.add_argument("--raw", action="store_true", help="Simulate ESP32-CAM raw binary POST")
    parser.add_argument("--batch", action="store_true", help="Run batch test on all sample_images")
    args = parser.parse_args()

    # Always verify health first
    healthy = test_health(args.health_url)
    if not healthy:
        print("Aborting test: Server is not healthy.")
        return

    if args.batch:
        print(f"\n--- Running Batch Test on {SAMPLE_DIR} ---")
        images = sorted(SAMPLE_DIR.glob("*.jpg")) + sorted(SAMPLE_DIR.glob("*.jpeg"))
        for img in images:
            test_predict(img, args.url, raw_binary=args.raw)
    elif args.image:
        test_predict(args.image, args.url, raw_binary=args.raw)
    else:
        # Default test leopard
        sample_img = SAMPLE_DIR / "leopard.jpg"
        if sample_img.is_file():
            test_predict(sample_img, args.url, raw_binary=args.raw)
        else:
            print("No image specified and default sample not found.")


if __name__ == "__main__":
    main()
