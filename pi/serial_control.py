
import serial
import time

arduino = serial.Serial(
    "/dev/ttyACM0",
    115200,
    timeout=0.2
)

time.sleep(2)

print("Raspberry Pi Motor Controller Ready!")
print("F = Forward")
print("B = Backward")
print("L = Left")
print("R = Right")
print("S = Stop")
print("Q = Quit")

try:
    while True:
        command = input("Enter command: ").strip().upper()

        if command == "Q":
            break

        if command not in ["F", "B", "L", "R", "S"]:
            print("Invalid command")
            continue

        if command == "S":
            arduino.write(b"S\n")
        else:
            # Send commands repeatedly for one second
            for i in range(10):
                arduino.write((command + "\n").encode())
                time.sleep(0.1)

            arduino.write(b"S\n")

        time.sleep(0.1)

        while arduino.in_waiting:
            response = arduino.readline().decode(
                errors="replace"
            ).strip()
            print("Arduino:", response)

finally:
    arduino.write(b"S\n")
    arduino.close()
    print("Connection closed")
