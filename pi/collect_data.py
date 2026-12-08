#!/usr/bin/env python3
"""Raspberry Pi rover: browser driving, MJPEG video and labeled CNN images.

Requires: python3-picamera2, python3-opencv, python3-serial
Arduino: /dev/ttyACM0, 115200 baud, commands F/B/L/R/S, 500 ms watchdog.
Browse: http://raspberrypi.local:8001/
"""

import csv
import json
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import serial
from picamera2 import Picamera2

SERIAL_PORT = "/dev/ttyACM0"
BAUD_RATE = 115200
WEB_PORT = 8001
CAPTURE_FPS = 5
COMMAND_INTERVAL = 0.12  # Send often enough for Arduino's 500 ms watchdog
BROWSER_TIMEOUT = 0.40  # Stop on missing browser updates
DATA_DIR = Path.home() / "Autonomous_Rover" / "data" / "raw"
LABELS = {"F": "FORWARD", "L": "LEFT", "R": "RIGHT"}
COMMANDS = {"F", "B", "L", "R", "S"}

PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rover Data Collector</title>
<style>
body{font:16px Arial,sans-serif;background:#14202c;color:white;max-width:780px;margin:20px auto;padding:0 14px}
h1{font-size:24px}#video{width:100%;max-width:640px;border-radius:10px;background:#253645}
button{font:inherit;font-weight:bold;border:0;border-radius:9px;padding:14px;margin:5px;touch-action:none;cursor:pointer}
.drive{background:#bddfff;color:#19324a;min-width:85px}
.start{background:#9fefbd}.stop{background:#ffb9aa}
#status{background:#273747;padding:14px;border-radius:8px;white-space:pre-wrap;margin:12px 0}
.controls{text-align:center;max-width:420px}small{color:#d2dce6}
</style>
</head>
<body>
<h1>Rover Data Collector</h1>
<p>Hold <b>W/A/S/D</b> or arrow keys to drive. Release to stop. <b>Space</b> stops.</p>
<div id="status">Connecting...</div>
<img id="video" src="/stream" alt="Live Pi camera">
<p><button class="start" onclick="record(true)">Start recording</button>
<button class="stop" onclick="record(false)">Stop recording</button></p>
<div class="controls">
<div><button class="drive" data-c="F">▲ Forward</button></div>
<div><button class="drive" data-c="L">◀ Left</button>
<button class="drive" data-c="S">■ Stop</button>
<button class="drive" data-c="R">Right ▶</button></div>
<div><button class="drive" data-c="B">▼ Reverse</button></div>
</div>
<p><small>Recording saves FORWARD, LEFT and RIGHT images, not reverse or stop.
Motor power should be OFF for the first test. This page requires the same network as your Pi.</small></p>
<script>
const map={w:'F',a:'L',s:'B',d:'R',ArrowUp:'F',ArrowLeft:'L',ArrowDown:'B',ArrowRight:'R'};
let held=null, heartbeat=null;
function send(c){fetch('/cmd?c='+c,{method:'POST',cache:'no-store'}).catch(()=>{});}
function release(){held=null;if(heartbeat)clearInterval(heartbeat);heartbeat=null;send('S');}
function press(c){if(c==='S'){release();return;}if(held===c)return;release();held=c;send(c);
  heartbeat=setInterval(()=>{if(held)send(held);},120);}
document.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();release();return;}
 const c=map[e.key]||map[e.key.toLowerCase()];if(c){e.preventDefault();press(c);}});
document.addEventListener('keyup',e=>{const c=map[e.key]||map[e.key.toLowerCase()];
 if(c&&held===c){e.preventDefault();release();}});
document.querySelectorAll('[data-c]').forEach(b=>{
 b.addEventListener('pointerdown',e=>{e.preventDefault();press(b.dataset.c);});
 b.addEventListener('pointerup',release);b.addEventListener('pointercancel',release);});
window.addEventListener('blur',release);window.addEventListener('pagehide',release);
document.addEventListener('visibilitychange',()=>{if(document.hidden)release();});
function record(on){fetch('/record/'+(on?'start':'stop'),{method:'POST'})
 .then(()=>status()).catch(()=>{});}
function status(){fetch('/status',{cache:'no-store'}).then(r=>r.json()).then(s=>{
 document.getElementById('status').textContent=
  (s.recording?'● RECORDING':'○ Not recording')+' | Frames: '+s.frames+
  '\nCommand: '+s.command+' | Arduino: '+(s.arduino_online?'Connected':'DISCONNECTED')+
  '\nRun: '+(s.run||'none')+(s.error?'\nError: '+s.error:'');
 }).catch(()=>{document.getElementById('status').textContent='Server unavailable — stop rover motor power';});}
setInterval(status,800);status();
</script>
</body></html>'''

lock = threading.RLock()
state = {
    "running": True,
    "command": "S",
    "last_browser_command": 0.0,
    "arduino_online": True,
    "error": "",
    "recording": False,
    "frames": 0,
    "run": "",
    "folder": None,
    "csv_file": None,
    "csv_writer": None,
    "jpeg": None,
}


def motor_loop(arduino):
    """Feed the Arduino watchdog and read its responses to prevent buffer buildup."""
    while True:
        with lock:
            if not state["running"]:
                break
            if time.monotonic() - state["last_browser_command"] > BROWSER_TIMEOUT:
                state["command"] = "S"
            command = state["command"]

        try:
            # The Arduino prints 'Received: ...' for each command. Drain replies.
            waiting = arduino.in_waiting
            if waiting:
                arduino.read(min(waiting, 4096))
            arduino.write(command.encode("ascii"))
        except (serial.SerialException, serial.SerialTimeoutException, OSError) as exc:
            print("Arduino serial error:", exc, flush=True)
            with lock:
                state["arduino_online"] = False
                state["error"] = str(exc)
                state["command"] = "S"
                state["recording"] = False
            break
        time.sleep(COMMAND_INTERVAL)

    try:
        if arduino.is_open:
            arduino.write(b"S")
    except (serial.SerialException, OSError):
        pass


def camera_loop(camera):
    interval = 1.0 / CAPTURE_FPS
    while True:
        with lock:
            if not state["running"]:
                break
        started = time.monotonic()
        try:
            frame = camera.capture_array()
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                continue
            image_bytes = jpeg.tobytes()
            with lock:
                state["jpeg"] = image_bytes
                cmd = state["command"]
                recent = time.monotonic() - state["last_browser_command"] <= BROWSER_TIMEOUT
                if state["recording"] and state["arduino_online"] and recent and cmd in LABELS:
                    state["frames"] += 1
                    filename = f"frame_{state['frames']:06d}.jpg"
                    (state["folder"] / "images" / filename).write_bytes(image_bytes)
                    state["csv_writer"].writerow([
                        f"images/{filename}", LABELS[cmd],
                        datetime.now().isoformat(timespec="milliseconds"),
                    ])
                    state["csv_file"].flush()
        except Exception as exc:
            print("Camera problem:", exc, flush=True)
            with lock:
                state["error"] = "Camera: " + str(exc)
            time.sleep(0.5)
        time.sleep(max(0, interval - (time.monotonic() - started)))


def start_recording():
    with lock:
        if state["recording"]:
            return
        if not state["arduino_online"]:
            raise RuntimeError("Arduino is disconnected; restart after reconnecting USB")
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        folder = DATA_DIR / name
        (folder / "images").mkdir(parents=True)
        handle = (folder / "labels.csv").open("w", newline="")
        writer = csv.writer(handle)
        writer.writerow(["filename", "label", "timestamp"])
        handle.flush()
        state.update(recording=True, frames=0, run=name, folder=folder,
                     csv_file=handle, csv_writer=writer)
        print("Recording started:", folder, flush=True)


def stop_recording():
    with lock:
        state["recording"] = False
        if state["csv_file"] is not None:
            state["csv_file"].close()
            state["csv_file"] = None
            state["csv_writer"] = None
        if state["run"]:
            print("Recording stopped:", state["frames"], "images", flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def respond(self, message, content_type="text/plain; charset=utf-8", status=200):
        data = message if isinstance(message, bytes) else message.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self.respond(PAGE, "text/html; charset=utf-8")
        elif path == "/favicon.ico":
            self.respond(b"", status=204)
        elif path == "/status":
            with lock:
                result = {k: state[k] for k in
                          ("recording", "frames", "command", "run", "arduino_online", "error")}
            self.respond(json.dumps(result), "application/json")
        elif path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    with lock:
                        if not state["running"]:
                            break
                        jpeg = state["jpeg"]
                    if jpeg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                    time.sleep(1.0 / CAPTURE_FPS)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
        else:
            self.respond("Not found. Open the main page at http://raspberrypi.local:8001/", status=404)

    def do_POST(self):
        path = urlparse(self.path)
        if path.path == "/cmd":
            command = parse_qs(path.query).get("c", ["S"])[0].upper()
            if command not in COMMANDS:
                return self.respond("Invalid command", status=400)
            with lock:
                if not state["arduino_online"]:
                    return self.respond("Arduino disconnected", status=503)
                state["command"] = command
                state["last_browser_command"] = time.monotonic()
            self.respond("OK")
        elif path.path == "/record/start":
            try:
                start_recording()
                self.respond("Recording")
            except RuntimeError as exc:
                self.respond(str(exc), status=503)
        elif path.path == "/record/stop":
            stop_recording()
            self.respond("Stopped")
        else:
            self.respond("Not found", status=404)


def main():
    print("Opening Arduino on", SERIAL_PORT, flush=True)
    camera = None
    server = None
    with serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.05, write_timeout=0.5) as arduino:
        time.sleep(2)  # Opening the USB serial port resets many Uno boards
        arduino.reset_input_buffer()
        arduino.write(b"S")
        camera = Picamera2()
        camera.configure(camera.create_video_configuration(
            main={"size": (640, 480), "format": "RGB888"}, buffer_count=3))
        camera.start()
        time.sleep(1)

        server = ThreadingHTTPServer(("0.0.0.0", WEB_PORT), Handler)
        server.daemon_threads = True
        motors = threading.Thread(target=motor_loop, args=(arduino,), daemon=True)
        capture = threading.Thread(target=camera_loop, args=(camera,), daemon=True)
        motors.start()
        capture.start()
        print(f"CONTROL PAGE: http://raspberrypi.local:{WEB_PORT}/", flush=True)
        print("Motor batteries OFF for the initial test.", flush=True)
        try:
            server.serve_forever(poll_interval=0.1)
        except KeyboardInterrupt:
            print("Stopping data collector...", flush=True)
        finally:
            with lock:
                state["command"] = "S"
                state["running"] = False
            motors.join(timeout=1)
            stop_recording()
            server.server_close()
            camera.stop()
            camera.close()
            try:
                arduino.write(b"S")
            except (serial.SerialException, serial.SerialTimeoutException, OSError):
                pass


if __name__ == "__main__":
    main()
