"""
Flask bridge between ESP32-CAM and the existing SpSeg + MegaDetector pipeline.

Configure these environment variables before running:
  SPSEG_REPO          path to the cloned bhlab/SpSeg repository
  MEGADETECTOR_MODEL  path to md_v4.1.0.pb
  SPSEG_MODEL         path to SpSeg_r152v2.hdf5 (or SpSeg_x.hdf5)
  SPECIES_THRESHOLD   optional classifier confidence threshold (default 0.65)

This adapter launches run_spseg.py for each uploaded image. It is a simple
prototype bridge; the models are reloaded for each request, so inference may
be slow. It does not claim validated field accuracy.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile

from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

SPSEG_REPO = Path(os.environ.get("SPSEG_REPO", r"C:\git\SpSeg")).resolve()
TOOLS_DIR = SPSEG_REPO / "tools"
RUN_SCRIPT = TOOLS_DIR / "run_spseg.py"
DETECTOR_MODEL = Path(os.environ.get(
    "MEGADETECTOR_MODEL", r"C:\spseg_models\md_v4.1.0.pb"
)).resolve()
CLASSIFIER_MODEL = Path(os.environ.get(
    "SPSEG_MODEL", r"C:\spseg_models\SpSeg_r152v2.hdf5"
)).resolve()
SPECIES_THRESHOLD = float(os.environ.get("SPECIES_THRESHOLD", "0.65"))

# SpSeg classification IDs from its published run_spseg.py.
ID_TO_PROJECT_LABEL = {
    "19": "leopard",
    "20": "monkey",  # rhesus macaque
    "18": "monkey",  # langur
    "21": "nilgai",
    "33": "wild_boar",
}
TARGET_LABELS = {"leopard", "wild_boar", "monkey", "nilgai"}

app = Flask(__name__)


def check_paths():
    missing = []
    for path, label in [
        (RUN_SCRIPT, "SpSeg tools/run_spseg.py"),
        (DETECTOR_MODEL, "MegaDetector model"),
        (CLASSIFIER_MODEL, "SpSeg classifier model"),
    ]:
        if not path.is_file():
            missing.append(f"{label}: {path}")
    return missing


@app.get("/")
def index():
    return jsonify({
        "service": "SpSeg Wildlife Farm Protection API",
        "endpoints": ["/health", "/predict"],
        "classes": ["leopard", "wild_boar", "monkey", "nilgai", "empty"],
        "note": "Other/uncertain detections return unknown, not empty."
    })


@app.get("/health")
def health():
    missing = check_paths()
    payload = {
        "status": "ok" if not missing else "configuration_error",
        "spseg_repo": str(SPSEG_REPO),
        "detector_model": str(DETECTOR_MODEL),
        "classifier_model": str(CLASSIFIER_MODEL),
        "missing": missing,
        "species_threshold": SPECIES_THRESHOLD,
    }
    return jsonify(payload), (200 if not missing else 503)


@app.post("/predict")
def predict():
    missing = check_paths()
    if missing:
        return jsonify({
            "error": "SpSeg is not configured. Set the required paths.",
            "missing": missing
        }), 503

    if "image" not in request.files:
        return jsonify({"error": "Upload an image in multipart field 'image'."}), 400

    try:
        img = Image.open(request.files["image"].stream).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Uploaded file is not a valid image."}), 400

    # SpSeg accepts JPEG/PNG. Save one image in a temporary folder and ask its
    # official runner to produce the normal JSON output.
    with tempfile.TemporaryDirectory(prefix="spseg_request_") as temp:
        temp_dir = Path(temp)
        image_path = temp_dir / "capture.jpg"
        output_path = temp_dir / "result.json"
        img.save(image_path, format="JPEG", quality=90)

        command = [
            sys.executable,
            str(RUN_SCRIPT),
            str(DETECTOR_MODEL),
            str(image_path),
            str(output_path),
            "--spseg_model",
            str(CLASSIFIER_MODEL),
            "--threshold",
            "0.85",
        ]

        try:
            completed = subprocess.run(
                command,
                cwd=str(TOOLS_DIR),
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return jsonify({
                "error": "SpSeg inference exceeded 240 seconds.",
                "note": "Check the Python environment and laptop performance."
            }), 504

        if completed.returncode != 0 or not output_path.exists():
            return jsonify({
                "error": "SpSeg inference failed.",
                "return_code": completed.returncode,
                "stderr": completed.stderr[-3000:],
                "stdout": completed.stdout[-1500:],
            }), 500

        try:
            result = json.loads(output_path.read_text(encoding="utf-8"))
            image_results = result.get("images", [])
            if not image_results:
                raise ValueError("SpSeg returned no image results")
            detections = image_results[0].get("detections", [])
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            return jsonify({"error": f"Could not parse SpSeg output: {exc}"}), 500

    animal_detections = [d for d in detections if d.get("category") == "1"]
    non_animal_detections = [d for d in detections if d.get("category") in {"2", "3"}]

    # A true blank is only returned when MegaDetector sees no animal, person,
    # or vehicle. Other wildlife or uncertain classifications return unknown.
    if not animal_detections:
        if non_animal_detections:
            return jsonify({
                "prediction": "unknown",
                "raw_prediction": "person_or_vehicle",
                "confidence": 0.0,
                "alert": False,
                "note": "A person or vehicle was detected; this is not an empty scene."
            })
        return jsonify({
            "prediction": "empty",
            "raw_prediction": "blank",
            "confidence": 1.0,
            "alert": False,
            "note": "No confident MegaDetector objects were returned; validate blank-scene behavior."
        })

    candidates = []
    for det in animal_detections:
        for classification in det.get("classifications", []):
            if not isinstance(classification, (list, tuple)) or len(classification) < 2:
                continue
            class_id = str(classification[0])
            try:
                confidence = float(classification[1])
            except (TypeError, ValueError):
                continue
            label = ID_TO_PROJECT_LABEL.get(class_id)
            if label in TARGET_LABELS:
                candidates.append({
                    "label": label,
                    "confidence": confidence,
                    "detector_confidence": float(det.get("conf", 0.0)),
                })

    if not candidates:
        return jsonify({
            "prediction": "unknown",
            "raw_prediction": "non_target_or_unclassified_animal",
            "confidence": 0.0,
            "alert": False,
            "note": "An animal was detected, but no selected target class was confidently identified."
        })

    best = max(candidates, key=lambda item: item["confidence"])
    accepted = best["label"] if best["confidence"] >= SPECIES_THRESHOLD else "unknown"
    return jsonify({
        "prediction": accepted,
        "raw_prediction": best["label"],
        "confidence": round(best["confidence"], 4),
        "detector_confidence": round(best["detector_confidence"], 4),
        "threshold": SPECIES_THRESHOLD,
        "alert": accepted in TARGET_LABELS,
        "note": "Prototype output; tune threshold on held-out local test images."
    })


if __name__ == "__main__":
    # Flask listens on the laptop LAN for the ESP32-CAM.
    app.run(host="0.0.0.0", port=5000, debug=False)
