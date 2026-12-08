#!/usr/bin/env python3
"""CNN path-following inference for the Raspberry Pi rover.

Uses the ONNX model exported by train_cnn.py. By default it only PRINTS
predictions; it will not drive unless --drive is explicitly supplied.

Example, prediction-only (leave motor batteries disconnected):
    python3 ~/Autonomous_Rover/pi/autonomous.py

Example, live movement (after testing with motors off and with a clear track):
    python3 ~/Autonomous_Rover/pi/autonomous.py --drive

Prerequisites: Raspberry Pi Camera Module 3, python3-picamera2, python3-opencv,
python3-serial, and a trained ONNX file at ~/Autonomous_Rover/models/rover_cnn.onnx.
The camera and Arduino serial port cannot be used by other programs at once.
"""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

LABELS = ["FORWARD", "LEFT", "RIGHT"]
COMMANDS = {"FORWARD": "F", "LEFT": "L", "RIGHT": "R"}
DEFAULT_MODEL = Path.home() / "Autonomous_Rover" / "models" / "rover_cnn.onnx"
SERIAL_PORT = "/dev/ttyACM0"
BAUD_RATE = 115200


def preprocess(frame, width, height, crop_top):
    """Match training: JPEG decode (OpenCV BGR), crop, resize, scale, NCHW."""
    success, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not success:
        raise RuntimeError("Could not encode camera frame")
    bgr = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Could not decode camera frame")
    top = int(bgr.shape[0] * crop_top)
    bgr = bgr[top:, :, :]
    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(bgr.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)


def predict(net, blob):
    net.setInput(blob)
    logits = net.forward().reshape(-1)
    if logits.size != len(LABELS):
        raise RuntimeError(f"Model output should have 3 values; got {logits.size}")
    # Numerical-stability adjustment for softmax.
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    best = int(np.argmax(probs))
    return LABELS[best], float(probs[best])


def main():
    parser = argparse.ArgumentParser(description="Rover CNN inference; no movement unless --drive")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--drive", action="store_true", help="ACTUALLY send movement commands to Arduino")
    parser.add_argument("--min-confidence", type=float, default=0.55,
                        help="Stop motors if model confidence is below this value")
    parser.add_argument("--fps", type=float, default=5.0, help="Inference rate (default: 5 Hz)")
    parser.add_argument("--check", action="store_true", help="Only check required Python libraries")
    args = parser.parse_args()

    if args.check:
        import serial  # noqa: F401
        from picamera2 import Picamera2  # noqa: F401
        print("Libraries ready. Waiting for a trained ONNX model.")
        return
    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be between 0 and 1")
    if args.fps <= 0:
        parser.error("--fps must be positive")

    model_file = args.model.expanduser()
    if not model_file.is_file():
        raise SystemExit(
            f"Trained CNN not found: {model_file}\n"
            "This is expected until we collect real driving data and train the CNN."
        )

    from picamera2 import Picamera2
    import serial

    config_path = model_file.with_name("model_info.json")
    config = {}
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("labels", LABELS) != LABELS:
        raise SystemExit("Model label order does not match FORWARD, LEFT, RIGHT")
    width = int(config.get("input_width", 128))
    height = int(config.get("input_height", 96))
    crop_top = float(config.get("crop_top_fraction", 0.20))

    net = cv2.dnn.readNetFromONNX(str(model_file))
    print("Loaded model:", model_file)
    print("Mode:", "DRIVE — motor movement ENABLED" if args.drive else "PREDICT ONLY — motors OFF")
    print("Press Ctrl+C to stop")
    if not args.drive:
        print("Motor batteries can remain disconnected during this test.")

    camera = None
    arduino = None
    recent_commands = deque(maxlen=3)
    try:
        if args.drive:
            arduino = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.05, write_timeout=0.4)
            time.sleep(2.0)  # USB serial opening normally resets the Uno
            arduino.reset_input_buffer()
            arduino.write(b"S")
            print("Arduino connected:", SERIAL_PORT)

        camera = Picamera2()
        camera.configure(camera.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"}, buffer_count=3
        ))
        camera.start()
        time.sleep(1.0)

        period = 1.0 / args.fps
        while True:
            tick = time.monotonic()
            frame = camera.capture_array()
            blob = preprocess(frame, width, height, crop_top)
            label, confidence = predict(net, blob)

            # Three-frame majority vote helps damp one-frame changes.
            proposed = COMMANDS[label] if confidence >= args.min_confidence else "S"
            recent_commands.append(proposed)
            command = "S"
            if len(recent_commands) == 3:
                for candidate in ("F", "L", "R"):
                    if recent_commands.count(candidate) >= 2:
                        command = candidate
                        break

            if arduino is not None:
                # The Uno echoes each command; empty its RX queue periodically.
                waiting = arduino.in_waiting
                if waiting:
                    arduino.read(min(waiting, 4096))
                arduino.write(command.encode("ascii"))

            print(f"Predicted: {label:7s} | Confidence: {confidence:.1%} | Command: {command}", flush=True)
            remaining = period - (time.monotonic() - tick)
            if remaining > 0:
                time.sleep(remaining)
            # The Arduino also has its own 500ms command watchdog.

    except KeyboardInterrupt:
        print("\nStopping autonomous program...")
    finally:
        if arduino is not None:
            try:
                arduino.write(b"S")
                arduino.flush()
            except (serial.SerialException, serial.SerialTimeoutException, OSError):
                pass
            arduino.close()
        if camera is not None:
            try:
                camera.stop()
            finally:
                camera.close()
        print("Stopped. Motor power can now be disconnected.")


if __name__ == "__main__":
    main()