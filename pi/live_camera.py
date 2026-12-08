
from picamera2 import Picamera2
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2
import time

# Initialize Raspberry Pi camera
camera = Picamera2()

camera.configure(
    camera.create_video_configuration(
        main={"size": (640, 480), "format": "RGB888"}
    )
)

camera.start()
time.sleep(2)


class CameraHandler(BaseHTTPRequestHandler):

    def do_GET(self):
        self.send_response(200)
        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame"
        )
        self.end_headers()

        try:
            while True:
                frame = camera.capture_array()

                success, jpeg = cv2.imencode(".jpg", frame)

                if not success:
                    continue

                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                self.wfile.write(jpeg.tobytes())
                self.wfile.write(b"\r\n")

        except (BrokenPipeError, ConnectionResetError):
            pass


try:
    print("Camera stream running on port 8000")
    HTTPServer(("0.0.0.0", 8000), CameraHandler).serve_forever()

except KeyboardInterrupt:
    print("Stopping camera...")

finally:
    camera.stop()
