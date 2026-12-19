#!/usr/bin/env python3
"""
Wildlife Farm Protection — Flask Inference API & Dashboard Backend.
Serves:
  - Web Dashboard: GET /
  - Status/Health: GET /health and GET /api/status
  - Real-time Inference: POST /predict (supports multipart uploads from Raspberry Pi agent and dashboard)
  - Sample Image Testing: GET /api/samples and POST /api/test-sample
  - Event History: GET /api/events and POST /api/events/clear
"""

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import time

from flask import Flask, jsonify, request, send_from_directory, render_template_string
import numpy as np
from PIL import Image, UnidentifiedImageError
import requests
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
MODEL_PATH = ROOT / "models" / "wildlife_model.keras"
LABELS_PATH = ROOT / "labels.txt"
STATIC_DIR = ROOT / "static"
UPLOADS_DIR = STATIC_DIR / "uploads"
SAMPLE_DIR = PROJECT_ROOT / "sample_images"
EVENTS_FILE = ROOT / "events.json"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (224, 224)
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.85"))
TARGET_CLASSES = {"leopard", "wild_boar", "monkey", "elephant"}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max payload

app = Flask(__name__, static_folder=str(STATIC_DIR))
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Global server state
model = None
labels = []
server_start_time = time.time()
inference_count = 0
last_camera_seen = None  # timestamp when physical camera posted
recent_events = []

# Load labels
if LABELS_PATH.exists():
    labels = [line.strip() for line in LABELS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
else:
    labels = ["leopard", "wild_boar", "monkey", "elephant", "empty"]
    print(f"WARNING: labels.txt not found at {LABELS_PATH}, using default 5 classes.")

# Load model
if MODEL_PATH.exists():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print(f"Loaded classifier model from: {MODEL_PATH}")
    except Exception as exc:
        print(f"ERROR loading model: {exc}")
else:
    print(f"WARNING: Model not found at {MODEL_PATH}. Run train.py before predicting.")

# Load existing events if available
if EVENTS_FILE.exists():
    try:
        with open(EVENTS_FILE, "r", encoding="utf-8") as f:
            recent_events = json.load(f)
    except Exception:
        recent_events = []


def save_events():
    global recent_events
    try:
        with open(EVENTS_FILE, "w", encoding="utf-8") as f:
            json.dump(recent_events[:100], f, indent=2)
    except Exception as e:
        print(f"Error saving events: {e}")


def run_inference(image_bytes, source="manual"):
    global inference_count, last_camera_seen, recent_events
    if model is None or not labels:
        return {"error": "Classifier model or labels are not loaded on server."}, 503

    try:
        img = Image.open(io.BytesIO(image_bytes))
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return {"error": "Invalid or corrupt image format. Please supply a valid JPEG or PNG file."}, 400

    # Save latest preview image
    latest_img_path = UPLOADS_DIR / "latest.jpg"
    try:
        img.save(latest_img_path, "JPEG", quality=85)
    except Exception as e:
        print(f"Failed to save latest image: {e}")

    # Preprocess
    img_resized = img.resize(IMAGE_SIZE)
    arr = np.asarray(img_resized, dtype=np.float32)
    batch = np.expand_dims(arr, axis=0)

    # Model inference
    scores = model.predict(batch, verbose=0)[0]
    if len(scores) != len(labels):
        return {"error": f"Model output size ({len(scores)}) does not match labels count ({len(labels)})."}, 500

    idx = int(np.argmax(scores))
    raw_label = labels[idx]
    confidence = float(scores[idx])

    # Thresholding logic
    accepted_label = raw_label if confidence >= CONFIDENCE_THRESHOLD else "unknown"
    alert = accepted_label in TARGET_CLASSES

    inference_count += 1
    now_iso = datetime.now(timezone.utc).isoformat()
    now_readable = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if source.lower().startswith(("raspberry pi", "raspberrypi")):
        last_camera_seen = time.time()

    probabilities = {labels[i]: round(float(scores[i]), 4) for i in range(len(labels))}

    event_record = {
        "id": inference_count,
        "timestamp": now_readable,
        "timestamp_iso": now_iso,
        "prediction": accepted_label,
        "raw_prediction": raw_label,
        "confidence": round(confidence, 4),
        "alert": alert,
        "threshold": CONFIDENCE_THRESHOLD,
        "source": source,
        "probabilities": probabilities,
        "image_url": "/static/uploads/latest.jpg"
    }

    recent_events.insert(0, event_record)
    if len(recent_events) > 100:
        recent_events = recent_events[:100]
    save_events()

    print(f"\n[AI INFERENCE #{inference_count}] Source: {source} ({len(image_bytes)} B) -> {accepted_label.upper()} ({confidence*100:.1f}%) | Alert: {'TRIGGERED' if alert else 'NO ALERT'}")

    return {
        "status": "success",
        "prediction": accepted_label,
        "raw_prediction": raw_label,
        "confidence": round(confidence, 4),
        "threshold": CONFIDENCE_THRESHOLD,
        "alert": alert,
        "probabilities": probabilities,
        "timestamp": now_readable,
        "source": source,
        "image_url": "/static/uploads/latest.jpg",
        "event_id": inference_count,
        "note": "Prototype inference for Wildlife Farm Protection."
    }, 200


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({
        "error": "Payload too large. Maximum supported image size is 16 MB."
    }), 413


@app.get("/")
def index():
    dashboard_file = STATIC_DIR / "dashboard.html"
    if dashboard_file.exists():
        return dashboard_file.read_text(encoding="utf-8"), 200, {"Content-Type": "text/html; charset=utf-8"}
    return jsonify({
        "service": "Wildlife Farm Protection API",
        "status": "online",
        "dashboard": "Place dashboard.html in static/"
    })


@app.get("/health")
@app.get("/api/status")
def health():
    uptime_seconds = int(time.time() - server_start_time)
    cam_online = False
    cam_last_seen_str = "Never"
    if last_camera_seen:
        diff = time.time() - last_camera_seen
        cam_online = diff < 60  # online if posted within last 60 seconds
        cam_last_seen_str = f"{int(diff)} seconds ago"

    payload = {
        "status": "ok",
        "service": "Wildlife Farm Protection AI System",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
        "labels": labels,
        "target_alert_classes": list(TARGET_CLASSES),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "total_inferences": inference_count,
        "uptime_seconds": uptime_seconds,
        "hardware_status": {
            "raspberry_pi_recently_seen": cam_online,
            "last_hardware_ping": cam_last_seen_str,
            "mode": "Live Raspberry Pi" if cam_online else "Simulated / Saved-Image Mode (No recent Raspberry Pi upload)"
        },
        "latest_event": recent_events[0] if recent_events else None
    }
    return jsonify(payload), (200 if model is not None and labels else 503)


@app.post("/predict")
def predict():
    source_header = request.headers.get("X-Camera-Source", "").strip()
    user_agent = request.headers.get("User-Agent", "")
    if source_header:
        # Allow named clients such as the Raspberry Pi agent to appear correctly in event logs.
        source = source_header[:64]
    else:
        source = "manual_upload"

    image_bytes = None

    # 1. Check for standard multipart form upload
    if "image" in request.files:
        file = request.files["image"]
        if file.filename != "":
            image_bytes = file.read()

    # 2. Also accept raw JPEG body uploads from compatible clients
    if not image_bytes:
        data = request.get_data()
        if data and len(data) > 0:
            image_bytes = data

    if not image_bytes:
        return jsonify({
            "error": "No image data found. Provide a multipart file in field 'image' or send raw JPEG bytes."
        }), 400

    result, code = run_inference(image_bytes, source=source)
    return jsonify(result), code


@app.get("/api/events")
def get_events():
    limit = request.args.get("limit", default=25, type=int)
    return jsonify({
        "total_events": len(recent_events),
        "events": recent_events[:limit]
    })


@app.post("/api/events/clear")
def clear_events():
    global recent_events
    recent_events = []
    save_events()
    return jsonify({"status": "success", "message": "Event history cleared."})


@app.get("/api/samples")
def list_samples():
    samples = []
    if SAMPLE_DIR.exists():
        for p in sorted(SAMPLE_DIR.glob("*.jpg")) + sorted(SAMPLE_DIR.glob("*.jpeg")) + sorted(SAMPLE_DIR.glob("*.png")):
            samples.append({
                "filename": p.name,
                "label_hint": p.stem,
                "size_bytes": p.stat().st_size
            })
    return jsonify({"samples": samples})


@app.post("/api/test-sample")
def test_sample():
    data = request.get_json(silent=True) or {}
    filename = data.get("filename")
    if not filename:
        return jsonify({"error": "Missing 'filename' parameter."}), 400

    target = SAMPLE_DIR / filename
    if not target.is_file() or not target.resolve().is_relative_to(SAMPLE_DIR.resolve()):
        return jsonify({"error": f"Sample file not found: {filename}"}), 404

    try:
        image_bytes = target.read_bytes()
    except Exception as e:
        return jsonify({"error": f"Could not read sample image: {e}"}), 500

    result, code = run_inference(image_bytes, source=f"sample_test:{filename}")
    return jsonify(result), code


@app.post("/api/fetch-cam-frame")
def fetch_cam_frame():
    data = request.get_json(silent=True) or {}
    cam_url = data.get("camera_url", "").strip()
    if not cam_url:
        return jsonify({"error": "Missing 'camera_url' parameter."}), 400

    if not cam_url.startswith("http://") and not cam_url.startswith("https://"):
        cam_url = "http://" + cam_url

    try:
        resp = requests.get(cam_url, timeout=6)
        if resp.status_code != 200:
            return jsonify({"error": f"Camera returned HTTP {resp.status_code}"}), 502
        result, code = run_inference(resp.content, source=f"camera_url ({cam_url})")
        return jsonify(result), code
    except Exception as e:
        return jsonify({"error": f"Could not reach camera at {cam_url}: {e}"}), 502


@app.post("/api/settings")
def update_settings():
    global CONFIDENCE_THRESHOLD
    data = request.get_json(silent=True) or {}
    if "threshold" in data:
        try:
            val = float(data["threshold"])
            if 0.10 <= val <= 0.99:
                CONFIDENCE_THRESHOLD = round(val, 2)
                print(f"[SETTINGS] Alert confidence threshold updated to: {CONFIDENCE_THRESHOLD*100:.0f}%")
                return jsonify({"status": "success", "threshold": CONFIDENCE_THRESHOLD})
        except ValueError:
            pass
    return jsonify({"error": "Invalid threshold. Provide a float between 0.10 and 0.99."}), 400


@app.get("/models/<path:filename>")
def serve_model_files(filename):
    model_dir = ROOT / "models"
    return send_from_directory(str(model_dir), filename)


if __name__ == "__main__":
    # Host on 0.0.0.0 so Raspberry Pi and local browsers can connect
    print("Starting Wildlife Farm Protection Server on http://127.0.0.1:5000 ...")
    app.run(host="0.0.0.0", port=5000, debug=False)
