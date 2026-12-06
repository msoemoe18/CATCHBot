"""
robot_link.py - sends drive commands from the laptop to Board S over USB.

Commands (same as typing in the Serial Monitor):
    F = forward, B = backward, L = slide left, R = slide right, S = stop
Example:  link.send("L", 500)   -> slide left for 500 ms

Run it by itself to drive the robot from the keyboard:
    python vision/robot_link.py COM5
"""

import sys
import time

import serial
from serial.tools import list_ports

BAUD = 115200
DEFAULT_SPEED = 150
DEFAULT_MS = 500


class RobotLink:
    def __init__(self, port, baud=BAUD):
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.timeout = 0.1
        # Keep these off so opening the port does NOT restart Board S
        self.ser.dtr = False
        self.ser.rts = False
        self.ser.open()
        time.sleep(1)                  # give Board S a moment
        self.ser.reset_input_buffer()  # throw away any old messages

    def send(self, cmd, ms=DEFAULT_MS, speed=DEFAULT_SPEED):
        """Send one command, e.g. send("L", 600). Returns the text that was sent."""
        line = f"{cmd.upper()} {int(ms)} {int(speed)}\n"
        self.ser.write(line.encode("ascii"))
        return line.strip()

    def stop(self):
        self.send("S")

    def read_replies(self):
        """Return any lines Board S printed back (like 'Sent L 500 ms ... ok')."""
        replies = []
        while self.ser.in_waiting:
            text = self.ser.readline().decode(errors="ignore").strip()
            if text:
                replies.append(text)
        return replies

    def close(self):
        try:
            self.stop()
        finally:
            self.ser.close()


def show_ports():
    print("COM ports on this laptop:")
    for p in list_ports.comports():
        print(f"   {p.device}  -  {p.description}")


if __name__ == "__main__":
    port = sys.argv[1] if len(sys.argv) > 1 else "COM5"

    try:
        link = RobotLink(port)
    except serial.SerialException as error:
        print(f"Could not open {port}: {error}")
        print("Is the Arduino Serial Monitor still open? Close it and try again.")
        show_ports()
        sys.exit(1)

    print(f"Connected to Board S on {port}.")
    print("Type a command like  L 500  or  F 300 200   (q = quit)")

    try:
        while True:
            text = input("> ").strip()
            if text.lower() == "q":
                break
            if not text:
                continue

            parts = text.split()
            cmd = parts[0].upper()
            if cmd not in ("F", "B", "L", "R", "S"):
                print("   Use F, B, L, R or S")
                continue

            ms = int(parts[1]) if len(parts) > 1 else DEFAULT_MS
            speed = int(parts[2]) if len(parts) > 2 else DEFAULT_SPEED

            print("   sent:", link.send(cmd, ms, speed))
            time.sleep(0.05)
            for reply in link.read_replies():
                print("   Board S says:", reply)
    finally:
        link.close()
        print("Stopped and disconnected.")