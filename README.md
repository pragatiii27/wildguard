# WildGuard — Raspberry Pi Wildlife Intrusion Protection System

This is the complete WildGuard project configured for a **Raspberry Pi + USB webcam + PIR motion sensor + buzzer**, with the existing MobileNetV2 image-classification model and Flask dashboard running on a laptop. **ESP32 firmware is not included or required.**

![Confusion matrix](server/models/confusion_matrix.png)

## Results

The classifier sorts a camera frame into 5 classes: leopard, wild boar, monkey, elephant, or empty.

| | |
|---|---|
| Model | MobileNetV2 (transfer learning, Keras) |
| Dataset | 200 Wikimedia Commons images, 40 per class (sources in `server/dataset/dataset_provenance.json`) |
| Test accuracy | 96.7% (29 of 30 test images) |
| Macro F1 | 0.966 |

The test set is small, so treat these numbers as a first check, not a field result. The training images are not in this repo; `server/fetch_dataset.py` downloads them again.


## System architecture

```text
PIR motion sensor + USB webcam + buzzer
              │
              ▼
      Raspberry Pi agent
      raspberry_pi/pi_agent.py
              │  image upload over local Wi-Fi
              ▼
 Laptop Flask API + MobileNetV2 model
      server/app.py  (/predict)
              │
              ├── JSON prediction/alert decision ──► Pi buzzer
              └── event log + live dashboard ──────► Browser
```

### Important deployment choice

The first version runs AI inference on the laptop, not the Raspberry Pi. This keeps the project compatible while the exact Pi model and memory are unknown. The Pi captures images and handles the PIR/buzzer; the laptop loads `server/models/wildlife_model.keras`. Both devices must be on the same reachable private network.

## Project structure

- `server/app.py` — Flask API, image preprocessing, model inference, event history, health endpoint, dashboard routes.
- `server/models/wildlife_model.keras` — trained classifier used by the API.
- `server/models/best_model.keras` — saved best model.
- `server/static/dashboard.html` — browser dashboard.
- `server/labels.txt` — class names.
- `server/events.json` — event history persistence.
- `raspberry_pi/pi_agent.py` — Pi webcam/PIR/API/buzzer agent; has simulation mode for testing without hardware.
- `raspberry_pi/test_pi_agent.py` — lightweight tests.
- `sample_images/` — sample images for API tests.
- `PROJECT_REPORT.md` — project report.
- `TESTING_CHECKLIST_AND_PRESENTATION.md` — testing/presentation checklist.

## 1. Run the AI server on the Windows laptop

Open PowerShell in the extracted `wildlife_farm_protection` project folder. Use the Python environment in which TensorFlow and the project dependencies work. If setting it up fresh:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start the server from the project root:

```powershell
python server/app.py
```

Keep this terminal open. In a second PowerShell window, verify the server and model:

```powershell
curl.exe http://127.0.0.1:5000/health
```

Check that `"model_loaded": true` appears. The dashboard is at `http://127.0.0.1:5000`.

## 2. Test inference before connecting the Raspberry Pi

With the Flask server running, open another PowerShell window in the project root:

```powershell
python server/test_client.py
```

Or use the Pi agent's simulation mode with a sample image:

```powershell
python -m pip install requests
python raspberry_pi/pi_agent.py --mode simulate --image sample_images/leopard.jpg --api-url http://127.0.0.1:5000/predict
python raspberry_pi/pi_agent.py --mode simulate --image sample_images/empty.jpg --api-url http://127.0.0.1:5000/predict
```

Simulation does not access a webcam, PIR, GPIO or buzzer. Confirm this test works before moving on.

## 3. Prepare the Raspberry Pi

On the Pi, identify the model and kit/expansion board first:

```bash
cat /proc/device-tree/model
```

Copy the `raspberry_pi` folder to the Pi. On Raspberry Pi OS, install dependencies:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip python3-opencv python3-rpi.gpio
cd raspberry_pi
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install requests
```

### Configure the laptop address

On Windows, run `ipconfig` and find the IPv4 address for the Wi-Fi adapter on the network shared with the Pi. On the Pi, set the API address (replace the example IP):

```bash
export WILDGUARD_API_URL="http://192.168.1.20:5000/predict"
curl http://192.168.1.20:5000/health
```

Use your real laptop IP, not the example address. The laptop Flask app listens on `0.0.0.0:5000`; if needed, allow TCP port 5000 through Windows Firewall on a trusted private network only. Do not expose the development server to the public internet.

### Test the USB webcam

```bash
ls /dev/video*
python -c "import cv2; c=cv2.VideoCapture(0); print('opened=',c.isOpened()); r,f=c.read(); print('frame=',r,None if f is None else f.shape); c.release()"
```

If the webcam does not open, check USB connection/permissions and test another camera index only if another `/dev/video*` device exists.

## 4. Hardware mode: do not guess the GPIO pins

The exact Raspberry Pi model and expansion-board pin mapping must be confirmed before running the live hardware loop. Raspberry Pi GPIO is **3.3 V only and is not 5 V tolerant**. Confirm the PIR output voltage and whether the kit buzzer is directly driven by a GPIO or controlled through a board/driver. Do not connect a buzzer or sensor based on guessed pin numbers.

After confirming the actual BCM GPIO numbers and safe electrical interface, set these on the Pi (replace the placeholders with numeric BCM pin numbers):

```bash
export PIR_GPIO="CONFIRMED_PIR_BCM_GPIO"
export BUZZER_GPIO="CONFIRMED_BUZZER_BCM_GPIO"
export WILDGUARD_HARDWARE_CONFIRMED=yes
python pi_agent.py --mode hardware
```

Do not literally paste the placeholder values. The agent uses `RPi.GPIO` with `GPIO.BCM` numbering. The Cognifront DATA socket mapping and built-in buzzer control are board-specific; verify the manual/schematic before enabling hardware mode. Stop the program with `Ctrl+C`; the agent turns its configured output off and cleans up GPIO on shutdown.

## API endpoints

- `GET /` — monitoring dashboard
- `GET /health` and `GET /api/status` — backend/model status
- `POST /predict` — image classification; multipart field name `image`
- `GET /api/events` — recent inference events
- `POST /api/test-image` — sample-image test, where supported by the current dashboard

## Classes and alert behavior

The model predicts one of `leopard`, `wild_boar`, `monkey`, `elephant`, or `empty`. The backend confidence threshold is configured in `server/app.py` (default 0.70 in this project). The Pi agent has an additional local minimum confidence setting (default 0.85) before activating the buzzer. `empty` should not trigger the buzzer. These are prototype classifiers, not guaranteed wildlife detection or life-safety systems; validate with real camera footage and supervise testing.

## Troubleshooting

- `model_loaded: false`: check the server's Python environment, TensorFlow compatibility, and that `server/models/wildlife_model.keras` exists.
- `Connection refused` from the Pi: check the laptop IP, Flask terminal, firewall, and that both devices can communicate on the network.
- No webcam frame: inspect `/dev/video*`, camera permissions, USB power and camera index.
- GPIO or buzzer does not work: stop the agent and verify the exact Pi/kit board and pin mapping before changing the configuration.
- Incorrect predictions: the model classifies the whole frame and can miss small, distant, occluded, or poorly lit animals. Review false positives/negatives before relying on alerts.
