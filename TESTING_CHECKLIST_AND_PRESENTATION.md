# WildGuard Raspberry Pi Testing Checklist & Presentation Notes

## A. Software/API tests (no hardware)

- [ ] From the project root, start the backend using `python server/app.py`.
- [ ] Open `http://127.0.0.1:5000/health` and verify `model_loaded` is `true`.
- [ ] Run `python server/test_client.py` and confirm an image prediction is returned.
- [ ] Run `python raspberry_pi/pi_agent.py --mode simulate --image sample_images/leopard.jpg --api-url http://127.0.0.1:5000/predict`.
- [ ] Repeat simulation with `sample_images/empty.jpg`; confirm no hardware is activated in simulation mode.
- [ ] Open `http://127.0.0.1:5000` and inspect the dashboard/event log.

## B. Raspberry Pi tests

- [ ] Identify the Pi model with `cat /proc/device-tree/model`.
- [ ] Record the expansion board/HAT model and its official pin map.
- [ ] Confirm the PIR output voltage is safe for the Pi's 3.3 V GPIO.
- [ ] Determine whether the kit buzzer is direct GPIO or board/driver controlled.
- [ ] Confirm the Pi can reach `http://LAPTOP_IP:5000/health`.
- [ ] Confirm the webcam appears under `/dev/video*` and produces frames in OpenCV.
- [ ] Only after all pin mappings and voltage levels are verified, configure `PIR_GPIO`, `BUZZER_GPIO` and `WILDGUARD_HARDWARE_CONFIRMED=yes`.
- [ ] Test motion detection in a controlled environment and verify buzzer behavior and cooldown.
- [ ] Test server disconnection; the buzzer should remain off when inference fails.
- [ ] Review false positives and false negatives before any field deployment.

## C. Suggested presentation flow

1. **Problem:** wildlife entering farmland can damage crops and create safety risks.
2. **Solution:** PIR-triggered camera capture with AI classification and an audible local alert.
3. **Architecture:** Raspberry Pi handles sensing and actuation; laptop runs the model/API and dashboard.
4. **Demonstration:** show `/health`, test a sample image, and inspect the dashboard event.
5. **Hardware demo:** if pinout and electrical safety have been verified, show PIR-triggered capture and buzzer response.
6. **Limitations/future work:** improve field data, evaluate night/low-light performance, and consider local inference after benchmarking the exact Pi model.

## Electrical safety

Do not guess GPIO numbers or connect 5 V logic to Raspberry Pi GPIO. Some integrated kit buzzers are not directly controlled by `gpiozero.Buzzer`; use the kit's documented driver/interface code when applicable.
