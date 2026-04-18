#!/usr/bin/env python3
"""
Example: Raspberry Pi emergency stop when HC-SR04 range < 10 cm.

Wire HC-SR04: VCC 5V (or 3.3V per module), GND, TRIG/ECHO to GPIO (use voltage divider
on ECHO if the sensor is 5V logic). Replace GPIO numbers and motor driver calls with your rover.

This is a sketch — test stand-still before enabling motors. The vision MacBook can do path
planning; the Pi should still enforce a hardware-ish stop for sensor glitches or network loss.
"""

import time

# Optional: pip install gpiozero RPi.GPIO on Raspberry Pi OS
try:
    from gpiozero import DistanceSensor, Motor
except ImportError:
    raise SystemExit("Install on Pi: sudo apt install python3-gpiozero (or pip install gpiozero)")

STOP_CM = 0.10
POLL_S = 0.05

# BCM pin numbers — change to match your wiring
TRIG_PIN = 23
ECHO_PIN = 24
# Example: gpiozero Motor(forward, backward)
# m = Motor(forward=17, backward=18)


def main() -> None:
    sensor = DistanceSensor(echo=ECHO_PIN, trigger=TRIG_PIN, max_distance=4.0)
    # m = Motor(...)
    print("HC-SR04 deadman running; Ctrl+C to exit")
    try:
        while True:
            d = float(sensor.distance)  # meters
            if d < STOP_CM:
                print(f"STOP: {d*100:.1f} cm — cut motors here")
                # m.stop()
            time.sleep(POLL_S)
    finally:
        sensor.close()


if __name__ == "__main__":
    main()
