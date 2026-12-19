
#!/usr/bin/env python3

# Ensures consistent type annotation behavior.
from __future__ import annotations

# Used to accept command-line arguments.
import argparse

# Used to convert API responses into JSON format.
import json

# Used to access environment variables and system settings.
import os

# Used for system-related operations and error output.
import sys

# Used for delays and time interval calculations.
import time

# Used to record the date and time of wildlife detection.
from datetime import datetime

# Used to handle image file paths.
from pathlib import Path

# Requests library is used for HTTP communication
# between Raspberry Pi and laptop Flask backend.
import requests


# ---------------------------------------------------------
# 1. TARGET WILDLIFE ANIMAL CLASSES
# ---------------------------------------------------------

# These are the animal classes that should trigger
# the wildlife intrusion alert.

TARGET_CLASSES = {
    "leopard",
    "wild_boar",
    "monkey",
    "elephant"
}


# ---------------------------------------------------------
# 2. GENERATE FLASK HEALTH CHECK URL
# ---------------------------------------------------------

def health_url_for(api_url: str) -> str:

    """
    Converts the Flask prediction URL into a health-check URL.

    Example:

    Input:
    http://192.168.1.20:5000/predict

    Output:
    http://192.168.1.20:5000/health

    The health endpoint checks whether the Flask server
    and AI classification model are ready.
    """

    if not api_url.rstrip("/").endswith("/predict"):

        raise ValueError(
            "API URL must end with /predict, "
            "e.g. http://192.168.1.20:5000/predict"
        )

    # Replace /predict with /health.
    return (
        api_url.rstrip("/")[:-len("/predict")]
        + "/health"
    )


# ---------------------------------------------------------
# 3. CHECK FLASK SERVER CONNECTION
# ---------------------------------------------------------

def check_server(api_url: str, timeout: float) -> dict:

    """
    Checks whether the laptop Flask backend is reachable.

    Communication:
    Raspberry Pi -> HTTP GET -> Flask /health

    The Flask server returns information about:
    - Server status
    - Whether the AI model is loaded

    Returns:
    Server response as a Python dictionary.
    """

    # Send HTTP GET request to the health endpoint.
    response = requests.get(
        health_url_for(api_url),
        timeout=timeout
    )

    # Raise an exception if HTTP response indicates an error.
    response.raise_for_status()

    # Convert JSON response into a Python dictionary.
    return response.json()


# ---------------------------------------------------------
# 4. SEND CAPTURED IMAGE TO FLASK BACKEND
# ---------------------------------------------------------

def send_image(
    image_bytes: bytes,
    api_url: str,
    timeout: float
) -> dict:

    """
    Sends the captured image from Raspberry Pi
    to the laptop Flask API for AI classification.

    Communication:
    Raspberry Pi -> HTTP POST -> Flask /predict

    The image is sent using multipart/form-data.

    Flask processes the image and returns:
    - Predicted animal
    - Confidence score
    - Alert status

    Returns:
    AI prediction as a Python dictionary.
    """

    # Check whether image data is empty.
    if not image_bytes:

        raise ValueError("Image data is empty")

    # Send image using HTTP POST request.
    response = requests.post(

        # Flask prediction endpoint.
        api_url,

        # Attach image as a JPEG file.
        files={
            "image": (
                "wildguard_capture.jpg",
                image_bytes,
                "image/jpeg"
            )
        },

        # Additional HTTP request headers.
        headers={

            # Identifies the image source.
            "X-Camera-Source": "Raspberry Pi",

            # Identifies the Raspberry Pi application.
            "User-Agent": "WildGuard-RaspberryPi/2.0"
        },

        # Maximum waiting time for server response.
        timeout=timeout
    )

    # Try converting the Flask response into JSON.
    try:

        result = response.json()

    except ValueError:

        # Handle cases where Flask returns non-JSON data.
        result = {
            "error": (
                "Server returned non-JSON response "
                f"(HTTP {response.status_code})"
            )
        }

    # Check whether the HTTP request was successful.
    if not response.ok:

        raise RuntimeError(
            f"AI server returned HTTP "
            f"{response.status_code}: {result}"
        )

    # Check whether the AI prediction was successful.
    if result.get("status") != "success":

        raise RuntimeError(
            f"AI server did not return a successful "
            f"prediction: {result}"
        )

    # Return prediction details to Raspberry Pi.
    return result


# ---------------------------------------------------------
# 5. SIMULATION MODE
# ---------------------------------------------------------

def simulate(
    image_path: Path,
    api_url: str,
    timeout: float
) -> int:

    """
    Simulation mode tests Flask communication
    without accessing physical hardware.

    It uses an already existing image instead of
    capturing a new image from the webcam.

    Steps:
    1. Check whether image exists.
    2. Check Flask server connection.
    3. Check whether AI model is loaded.
    4. Send image to Flask.
    5. Display prediction.

    No PIR sensor, webcam or GPIO is accessed.
    """

    # Check whether the given image file exists.
    if not image_path.is_file():

        print(
            f"[ERROR] Image not found: {image_path}",
            file=sys.stderr
        )

        return 2

    try:

        # Display Flask API URL.
        print(f"[CHECK] Flask API: {api_url}")

        # Check whether Flask server is running.
        health = check_server(api_url, timeout)

        print(
            f"[CHECK] Server status={health.get('status')}; "
            f"model_loaded={health.get('model_loaded')}"
        )

        # Ensure AI model is loaded before sending image.
        if not health.get("model_loaded"):

            print(
                "[ERROR] API is reachable, "
                "but the model is not loaded.",
                file=sys.stderr
            )

            return 1

        # Read image file as binary data.
        image_data = image_path.read_bytes()

        # Send image to Flask and receive prediction.
        result = send_image(
            image_data,
            api_url,
            timeout
        )

    # Handle network, API and file-related errors.
    except (
        requests.RequestException,
        RuntimeError,
        ValueError,
        OSError
    ) as exc:

        print(
            f"[ERROR] {exc}",
            file=sys.stderr
        )

        return 1

    # Display AI prediction in formatted JSON.
    print(json.dumps(result, indent=2))

    print(
        "\n[SIMULATION] No PIR, webcam, GPIO, "
        "or buzzer was used."
    )

    return 0


# ---------------------------------------------------------
# 6. CAPTURE IMAGE USING USB WEBCAM
# ---------------------------------------------------------

def capture_jpeg(camera) -> bytes:

    """
    Captures an image using the USB webcam.

    OpenCV is used for camera access and image processing.

    Steps:
    1. Read multiple frames from webcam.
    2. Select the latest valid frame.
    3. Convert frame into JPEG format.
    4. Convert JPEG image into bytes.

    Returns:
    JPEG image in byte format.
    """

    # Import OpenCV for camera operations.
    import cv2

    # Initially no frame is available.
    frame = None

    # Read five frames to obtain a usable camera image.
    for _ in range(5):

        # Capture one frame from USB webcam.
        ok, candidate = camera.read()

        # Store frame if successfully captured.
        if ok and candidate is not None:

            frame = candidate

        # Short delay between frame captures.
        time.sleep(0.12)

    # Check whether a valid frame was captured.
    if frame is None:

        raise RuntimeError(
            "USB webcam did not return a frame. "
            "Check camera connection/index."
        )

    # Convert captured frame into JPEG format.
    # JPEG quality is configured to 85.
    ok, encoded = cv2.imencode(
        ".jpg",
        frame,
        [
            int(cv2.IMWRITE_JPEG_QUALITY),
            85
        ]
    )

    # Check whether JPEG encoding succeeded.
    if not ok:

        raise RuntimeError(
            "Could not encode webcam frame as JPEG"
        )

    # Return JPEG image as binary data.
    return encoded.tobytes()


# ---------------------------------------------------------
# 7. MAIN HARDWARE OPERATION
# ---------------------------------------------------------

def run_hardware(
    api_url: str,
    timeout: float,
    cooldown: float,
    min_confidence: float,
    camera_index: int,
    pir_bounce: float,
    buzzer_seconds: float
) -> int:

    """
    Main hardware control function.

    Responsible for:
    - Initializing GPIO pins.
    - Reading PIR sensor input.
    - Capturing webcam images.
    - Sending images to Flask.
    - Receiving wildlife predictions.
    - Activating buzzer alerts.

    GPIO pins use BCM numbering.
    """

    # -----------------------------------------------------
    # 7.1 HARDWARE SAFETY CONFIRMATION
    # -----------------------------------------------------

    # Hardware mode is disabled by default.
    # User must explicitly confirm that wiring is verified.

    if (
        os.getenv(
            "WILDGUARD_HARDWARE_CONFIRMED",
            ""
        ).strip().lower() != "yes"
    ):

        print(
            "[BLOCKED] Hardware mode is locked for safety. "
            "After checking wiring and pin mapping, "
            "set WILDGUARD_HARDWARE_CONFIRMED=yes.",
            file=sys.stderr
        )

        return 2

    # -----------------------------------------------------
    # 7.2 READ GPIO PIN CONFIGURATION
    # -----------------------------------------------------

    # Read PIR sensor BCM GPIO number.
    pir_text = os.getenv(
        "PIR_GPIO",
        ""
    ).strip()

    # Read buzzer BCM GPIO number.
    buzzer_text = os.getenv(
        "BUZZER_GPIO",
        ""
    ).strip()

    # Ensure both GPIO pin numbers are configured.
    if not pir_text or not buzzer_text:

        print(
            "[ERROR] Set PIR_GPIO and BUZZER_GPIO "
            "to confirmed BCM pin numbers; "
            "do not guess the Cognifront DATA mapping.",
            file=sys.stderr
        )

        return 2

    # Convert GPIO pin values from strings into integers.
    try:

        pir_pin = int(pir_text)

        buzzer_pin = int(buzzer_text)

    except ValueError:

        print(
            "[ERROR] PIR_GPIO and BUZZER_GPIO "
            "must be integer BCM pin numbers.",
            file=sys.stderr
        )

        return 2

    # Validate GPIO pin numbers.
    # Both pins must be different and within BCM 0-27.
    if (
        pir_pin == buzzer_pin
        or not (
            0 <= pir_pin <= 27
            and 0 <= buzzer_pin <= 27
        )
    ):

        print(
            "[ERROR] Choose two different valid "
            "BCM GPIO numbers (0-27).",
            file=sys.stderr
        )

        return 2

    # -----------------------------------------------------
    # 7.3 IMPORT HARDWARE LIBRARIES
    # -----------------------------------------------------

    try:

        # OpenCV for USB webcam access.
        import cv2

        # RPi.GPIO for controlling Raspberry Pi GPIO pins.
        import RPi.GPIO as GPIO

    except ImportError as exc:

        print(
            f"[ERROR] Missing hardware dependency: "
            f"{exc}. See README.md.",
            file=sys.stderr
        )

        return 2

    # Initially no camera is connected.
    camera = None

    # Tracks whether GPIO pins have been configured.
    configured = False

    try:

        # -------------------------------------------------
        # 7.4 CONFIGURE RASPBERRY PI GPIO
        # -------------------------------------------------

        # Disable GPIO warning messages.
        GPIO.setwarnings(False)

        # Select BCM GPIO numbering.
        GPIO.setmode(GPIO.BCM)

        # Configure PIR sensor pin as INPUT.
        # PIR sends a digital signal when motion is detected.
        GPIO.setup(
            pir_pin,
            GPIO.IN,
            pull_up_down=GPIO.PUD_DOWN
        )

        # Configure buzzer pin as OUTPUT.
        # Initially set buzzer to LOW (OFF).
        GPIO.setup(
            buzzer_pin,
            GPIO.OUT,
            initial=GPIO.LOW
        )

        # Mark GPIO configuration as successful.
        configured = True

        # -------------------------------------------------
        # 7.5 INITIALIZE USB WEBCAM
        # -------------------------------------------------

        # Open USB webcam using selected camera index.
        camera = cv2.VideoCapture(camera_index)

        # Check whether webcam opened successfully.
        if not camera.isOpened():

            raise RuntimeError(
                f"Cannot open USB webcam index "
                f"{camera_index}. Try --camera-index 1 "
                "or check `ls /dev/video*`."
            )

        # -------------------------------------------------
        # 7.6 CHECK FLASK BACKEND CONNECTION
        # -------------------------------------------------

        # Verify laptop Flask server is reachable.
        health = check_server(
            api_url,
            timeout
        )

        # Ensure AI classification model is loaded.
        if not health.get("model_loaded"):

            raise RuntimeError(
                "Flask server is reachable, "
                "but model_loaded is false."
            )

        # -------------------------------------------------
        # 7.7 DISPLAY SYSTEM STATUS
        # -------------------------------------------------

        print(
            "[READY] WildGuard running with "
            "RPi.GPIO (BCM numbering). "
            "Press Ctrl+C to stop."
        )

        print(
            f"[READY] PIR=BCM{pir_pin}; "
            f"buzzer=BCM{buzzer_pin}; "
            f"webcam index={camera_index}"
        )

        print(
            f"[READY] API={api_url}"
        )

        # Stores the time of the last processed motion event.
        # Used to implement the cooldown period.
        last_event = 0.0

        # Stores the last accepted PIR HIGH trigger time.
        # Used to prevent repeated triggers.
        last_high = 0.0

        # -------------------------------------------------
        # 7.8 CONTINUOUS MOTION MONITORING LOOP
        # -------------------------------------------------

        # Runs continuously until the program is stopped.
        while True:

            # Read PIR sensor digital input.
            # HIGH means motion detected.
            motion = (
                GPIO.input(pir_pin) == GPIO.HIGH
            )

            # Get monotonic time for measuring intervals.
            now = time.monotonic()

            # -------------------------------------------------
            # 7.9 PIR TRIGGER FILTERING
            # -------------------------------------------------

            # Process motion only if:
            # 1. PIR sensor output is HIGH.
            # 2. Minimum PIR bounce interval has passed.

            if (
                motion
                and (now - last_high) >= pir_bounce
            ):

                # Update last accepted PIR trigger time.
                last_high = now

                # -------------------------------------------------
                # 7.10 APPLY MOTION COOLDOWN
                # -------------------------------------------------

                # Process the event only if cooldown has passed.
                # Prevents excessive image capture and API requests.

                if now - last_event >= cooldown:

                    # Update time of the last processed event.
                    last_event = now

                    # Display timestamp and detection message.
                    print(
                        f"[{datetime.now().isoformat(timespec='seconds')}] "
                        "Motion detected; capturing image..."
                    )

                    try:

                        # -----------------------------------------
                        # 7.11 CAPTURE AND SEND IMAGE
                        # -----------------------------------------

                        # Capture image using USB webcam.
                        captured_image = capture_jpeg(
                            camera
                        )

                        # Send captured image to Flask backend.
                        # Receive AI classification response.
                        result = send_image(
                            captured_image,
                            api_url,
                            timeout
                        )

                        # -----------------------------------------
                        # 7.12 EXTRACT AI PREDICTION
                        # -----------------------------------------

                        # Extract predicted animal name.
                        # Convert it into lowercase.
                        prediction = str(
                            result.get(
                                "prediction",
                                "unknown"
                            )
                        ).lower()

                        # Extract confidence score.
                        confidence = float(
                            result.get(
                                "confidence",
                                0.0
                            )
                        )

                        # Extract alert status from Flask.
                        # If alert field is missing, check whether
                        # prediction belongs to target animal classes.
                        api_alert = bool(
                            result.get(
                                "alert",
                                prediction in TARGET_CLASSES
                            )
                        )

                        # -----------------------------------------
                        # 7.13 WILDLIFE ALERT DECISION
                        # -----------------------------------------

                        # Buzzer activates only if ALL conditions
                        # are satisfied:
                        #
                        # 1. Flask indicates an alert.
                        # 2. Animal belongs to TARGET_CLASSES.
                        # 3. Confidence is >= minimum threshold.

                        if (
                            api_alert
                            and prediction in TARGET_CLASSES
                            and confidence >= min_confidence
                        ):

                            # Set buzzer GPIO HIGH (ON).
                            GPIO.output(
                                buzzer_pin,
                                GPIO.HIGH
                            )

                            # Keep buzzer active for configured time.
                            time.sleep(
                                buzzer_seconds
                            )

                            # Set buzzer GPIO LOW (OFF).
                            GPIO.output(
                                buzzer_pin,
                                GPIO.LOW
                            )

                            # Display wildlife alert details.
                            print(
                                f"[ALERT] Wildlife={prediction}; "
                                f"confidence={confidence:.1%}; "
                                "buzzer activated."
                            )

                        else:

                            # No target wildlife alert generated.
                            print(
                                f"[INFO] No alert: "
                                f"prediction={prediction}; "
                                f"confidence={confidence:.1%}."
                            )

                    # ---------------------------------------------
                    # 7.14 HANDLE EVENT-LEVEL ERRORS
                    # ---------------------------------------------

                    # Handles network failures, API errors,
                    # image capture errors and invalid responses.

                    except (
                        requests.RequestException,
                        RuntimeError,
                        ValueError,
                        OSError
                    ) as exc:

                        # Ensure buzzer remains OFF on failure.
                        GPIO.output(
                            buzzer_pin,
                            GPIO.LOW
                        )

                        # Display error message.
                        print(
                            f"[ERROR] Event failed; "
                            f"buzzer left off: {exc}",
                            file=sys.stderr
                        )

            # Small delay prevents excessive CPU usage.
            time.sleep(0.05)

    # ---------------------------------------------------------
    # 8. HANDLE PROGRAM INTERRUPTION
    # ---------------------------------------------------------

    # Ctrl+C stops the infinite monitoring loop gracefully.
    except KeyboardInterrupt:

        print(
            "\n[STOP] Stopping WildGuard..."
        )

    # Handle unexpected hardware startup/runtime errors.
    except Exception as exc:

        print(
            f"[ERROR] Hardware startup/runtime error: {exc}",
            file=sys.stderr
        )

        return 1

    # ---------------------------------------------------------
    # 9. CLEANUP HARDWARE RESOURCES
    # ---------------------------------------------------------

    finally:

        # Check whether GPIO pins were configured.
        if configured:

            try:

                # Ensure buzzer is OFF before cleanup.
                GPIO.output(
                    buzzer_pin,
                    GPIO.LOW
                )

                # Release PIR and buzzer GPIO resources.
                GPIO.cleanup(
                    [pir_pin, buzzer_pin]
                )

            except Exception:

                # Ignore cleanup errors.
                pass

        # Release USB webcam resources.
        if camera is not None:

            camera.release()

    # Return successful execution status.
    return 0


# ---------------------------------------------------------
# 10. MAIN FUNCTION - PROGRAM ENTRY POINT
# ---------------------------------------------------------

def main() -> int:

    """
    Main entry point of WildGuard Raspberry Pi agent.

    Accepts command-line arguments and selects
    simulation mode or hardware mode.
    """

    # Create command-line argument parser.
    parser = argparse.ArgumentParser(

        description=(
            "WildGuard Raspberry Pi 3 agent "
            "(RPi.GPIO + BCM)"
        )
    )

    # -----------------------------------------------------
    # 10.1 MODE SELECTION
    # -----------------------------------------------------

    # Select simulation or hardware mode.
    # Simulation mode is the default.
    parser.add_argument(
        "--mode",
        choices=("simulate", "hardware"),
        default="simulate"
    )

    # -----------------------------------------------------
    # 10.2 IMAGE PATH
    # -----------------------------------------------------

    # Required when simulation mode is selected.
    parser.add_argument(
        "--image",
        type=Path,
        help="Image path required for simulation mode"
    )

    # -----------------------------------------------------
    # 10.3 FLASK API URL
    # -----------------------------------------------------

    # Laptop Flask prediction endpoint.
    # Can also be configured through an environment variable.
    parser.add_argument(
        "--api-url",
        default=os.getenv(
            "WILDGUARD_API_URL",
            "http://127.0.0.1:5000/predict"
        ),
        help="Laptop Flask URL ending in /predict"
    )

    # -----------------------------------------------------
    # 10.4 API TIMEOUT
    # -----------------------------------------------------

    # Maximum time to wait for Flask response.
    parser.add_argument(
        "--timeout",
        type=float,
        default=float(
            os.getenv(
                "API_TIMEOUT_SECONDS",
                "30"
            )
        )
    )

    # -----------------------------------------------------
    # 10.5 MOTION COOLDOWN
    # -----------------------------------------------------

    # Minimum time between processed motion events.
    parser.add_argument(
        "--cooldown",
        type=float,
        default=float(
            os.getenv(
                "MOTION_COOLDOWN_SECONDS",
                "10"
            )
        )
    )

    # -----------------------------------------------------
    # 10.6 AI CONFIDENCE THRESHOLD
    # -----------------------------------------------------

    # Minimum confidence required to activate buzzer.
    # Default value is 0.85 (85%).
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=float(
            os.getenv(
                "ALERT_MIN_CONFIDENCE",
                "0.85"
            )
        )
    )

    # -----------------------------------------------------
    # 10.7 WEBCAM INDEX
    # -----------------------------------------------------

    # Default webcam index is 0.
    parser.add_argument(
        "--camera-index",
        type=int,
        default=int(
            os.getenv(
                "CAMERA_INDEX",
                "0"
            )
        )
    )

    # -----------------------------------------------------
    # 10.8 PIR BOUNCE INTERVAL
    # -----------------------------------------------------

    # Minimum seconds between accepted PIR HIGH triggers.
    parser.add_argument(
        "--pir-bounce",
        type=float,
        default=1.0,
        help="Minimum seconds between PIR high triggers"
    )

    # -----------------------------------------------------
    # 10.9 BUZZER DURATION
    # -----------------------------------------------------

    # Duration for which buzzer remains ON.
    parser.add_argument(
        "--buzzer-seconds",
        type=float,
        default=0.7
    )

    # Parse all command-line arguments.
    args = parser.parse_args()

    # -----------------------------------------------------
    # 10.10 VALIDATE ARGUMENT VALUES
    # -----------------------------------------------------

    # Ensure timeout and buzzer duration are positive.
    # Cooldown and PIR bounce cannot be negative.

    if (
        args.timeout <= 0
        or args.cooldown < 0
        or args.pir_bounce < 0
        or args.buzzer_seconds <= 0
    ):

        parser.error(
            "timeout and buzzer-seconds must be positive; "
            "cooldown and pir-bounce cannot be negative"
        )

    # Ensure confidence threshold is between 0 and 1.
    if not 0 <= args.min_confidence <= 1:

        parser.error(
            "--min-confidence must be between 0 and 1"
        )

    # -----------------------------------------------------
    # 10.11 EXECUTE SELECTED MODE
    # -----------------------------------------------------

    # If simulation mode is selected:
    if args.mode == "simulate":

        # Image path is compulsory in simulation mode.
        if args.image is None:

            parser.error(
                "--image is required with --mode simulate"
            )

        # Run simulation using an existing image.
        return simulate(
            args.image,
            args.api_url,
            args.timeout
        )

    # If hardware mode is selected:
    # Start actual PIR, webcam and buzzer operation.

    return run_hardware(
        args.api_url,
        args.timeout,
        args.cooldown,
        args.min_confidence,
        args.camera_index,
        args.pir_bounce,
        args.buzzer_seconds
    )


# ---------------------------------------------------------
# 11. PROGRAM EXECUTION
# ---------------------------------------------------------

# This condition checks whether this Python file
# is being executed directly.

# If yes, call main() and exit with its return status.

if __name__ == "__main__":

    raise SystemExit(
        main()
    )

# =========================================================
#              END OF WILDGUARD PI AGENT
# =========================================================
