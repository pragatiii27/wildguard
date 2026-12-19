# WildGuard: Raspberry Pi-Based Wildlife Intrusion Protection System

## Abstract
WildGuard is an IoT-assisted wildlife intrusion monitoring prototype for farms. A Raspberry Pi uses a PIR motion sensor to detect movement and a USB webcam to capture a frame. The frame is sent over a local network to a Flask inference server running on a laptop. A trained MobileNetV2 classifier predicts one of five classes: `leopard`, `wild_boar`, `monkey`, `elephant`, or `empty`. The API returns a JSON decision, the dashboard records events, and the Raspberry Pi can activate a buzzer when a configured target class passes the confidence checks.

## System architecture

```text
PIR sensor ──► Raspberry Pi agent ◄── USB webcam
                     │
                     │ JPEG over local Wi-Fi
                     ▼
          Laptop: Flask REST API
          + MobileNetV2 model
                     │
          ┌──────────┴──────────┐
          ▼                     ▼
 JSON prediction/alert     Web dashboard + event log
          │
          ▼
 Raspberry Pi buzzer (hardware mode)
```

## Main modules

1. **Raspberry Pi agent (`raspberry_pi/pi_agent.py`)** — supports a hardware-free simulation mode and a hardware mode for webcam capture, PIR motion detection, API communication, cooldown, confidence gating and buzzer control.
2. **Flask inference API (`server/app.py`)** — validates image uploads, preprocesses images, loads the trained model, returns predictions and maintains event history.
3. **MobileNetV2 classifier (`server/models/wildlife_model.keras`)** — classifies the whole image into the configured wildlife/background classes.
4. **Web dashboard (`server/static/dashboard.html`)** — shows prediction results, confidence values, latest image and event history.
5. **Test images and scripts** — support API smoke tests without connecting physical hardware.

## Processing workflow

1. The PIR sensor reports motion to the Raspberry Pi.
2. The Pi captures a frame from the USB webcam.
3. The Pi sends the JPEG image to the laptop's `/predict` endpoint over the local network.
4. The Flask API preprocesses the image and runs model inference.
5. The API returns the predicted class, confidence, probabilities and alert decision as JSON.
6. If a target class passes both the backend and Pi-side confidence conditions, the Pi agent briefly activates the buzzer.
7. The server stores an event and the dashboard displays it.

## Software and hardware

- Raspberry Pi with Raspberry Pi OS
- USB webcam
- PIR motion sensor
- Buzzer or the kit's supported buzzer driver/interface
- Laptop running Python, Flask and TensorFlow
- Local Wi-Fi network reachable by both devices

The exact Raspberry Pi model and expansion-board wiring must be checked before hardware mode is enabled. Raspberry Pi GPIO uses 3.3 V logic and is not 5 V tolerant. The integrated buzzer may require board-specific control rather than a direct GPIO connection.

## Model and limitations

The classifier outputs one of `leopard`, `wild_boar`, `monkey`, `elephant`, or `empty`. The backend confidence threshold is configurable in `server/app.py`; the Pi agent applies an additional local confidence threshold before sounding the buzzer. The model classifies an entire image rather than locating objects. It may miss distant, occluded, poorly lit or unfamiliar animals, and its confidence is not a guarantee. Validate with real field images and supervise testing; this prototype is not a certified life-safety system.

## How to run

Follow the root `README.md` for complete setup instructions. Start the Flask server on the laptop, confirm `/health` reports `model_loaded: true`, test with sample images in simulation mode, and only then configure the actual Raspberry Pi GPIO after verifying the kit pinout and voltage levels.
