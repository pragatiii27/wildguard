# WildGuard Raspberry Pi 3 agent

This folder contains the Raspberry Pi-side program. It uses `RPi.GPIO` and `GPIO.BCM` numbering.

## What runs where

- **Laptop:** runs `server/app.py`, the trained wildlife model, API, and dashboard.
- **Raspberry Pi 3 Model B+:** runs `raspberry_pi/pi_agent.py`; reads the PIR, captures from a USB webcam, sends the image to the laptop API, and activates the configured buzzer output when the API returns a wildlife alert.

## 1. First test without hardware

On the laptop, start the Flask server from the project root:

```bash
python server/app.py
```

On the Pi, identify the laptop's LAN IPv4 address (Windows: `ipconfig`; use the IPv4 address for the same Wi-Fi/LAN, not `127.0.0.1`). Ensure the Pi and laptop are on the same network and the laptop firewall allows port 5000.

On Raspberry Pi OS, from this folder:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip python3-opencv python3-rpi.gpio
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install requests
```

Use your laptop address in place of `192.168.1.20`:

```bash
python pi_agent.py --mode simulate --image ../sample_images/leopard.jpg --api-url http://192.168.1.20:5000/predict
```

This test does not access the webcam, PIR, or GPIO. A successful response should print a JSON prediction.

## 2. Check USB webcam separately

```bash
ls /dev/video*
python -c "import cv2; c=cv2.VideoCapture(0); print('camera opened:', c.isOpened()); c.release()"
```

If camera index 0 fails, try `--camera-index 1` later. Make sure the webcam is plugged into the Pi.

## 3. Hardware mode — do not guess the pins

The Cognifront training kit's yellow DATA socket labels are not enough to prove their mapping to BCM GPIO pins. Before enabling hardware mode, confirm the kit's pin mapping from its manual/schematic and identify the PIR module's output voltage. Pi GPIO is 3.3 V logic and is **not 5 V tolerant**.

When you have confirmed the actual wiring, set environment variables in the same terminal. The following numbers are examples only and must not be copied unless they match your wiring:

```bash
export PIR_GPIO=17
export BUZZER_GPIO=18
export WILDGUARD_HARDWARE_CONFIRMED=yes
```

Then run (substitute your laptop IP):

```bash
python pi_agent.py --mode hardware --api-url http://192.168.1.20:5000/predict
```

The program refuses to start hardware mode unless the confirmation flag and both BCM pin numbers are supplied. BCM numbering differs from physical header numbering. The built-in buzzer on an expansion kit may be controlled through a board-specific circuit and may not map to a GPIO in the way an external buzzer does; verify before using it.

Stop with `Ctrl+C`. The code turns its configured buzzer output off and cleans up GPIO on exit.
