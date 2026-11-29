"""
Hardware check for the Arduino LEDs. No camera, video or model needed.

    python test_leds.py                 # finds the Arduino automatically
    python test_leds.py --port COM3
    python test_leds.py --seconds 3     # hold each LED longer

What you should SEE on the board, in this order:
    1 -> only GREEN        2 -> only the small-vehicle LED
    3 -> only BLUE         4 -> only RED
    then ~4 s of silence   -> ALL LEDs blink together (no-signal failsafe)
    then 0                 -> all LEDs off
"""
import argparse
import sys
import time

import realtime as rt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", default="auto", help="'auto' or e.g. COM3")
    p.add_argument("--baud", type=int, default=9600)
    p.add_argument("--seconds", type=float, default=2.0, help="how long each LED is held")
    args = p.parse_args()

    link = rt.ArduinoLink(args.port, args.baud)
    if not link.connect():
        sys.exit("Could not connect to the Arduino (see message above).")

    expected = {1: "only GREEN", 2: "only the SMALL-vehicle LED", 3: "only BLUE", 4: "only RED"}
    try:
        for code in (1, 2, 3, 4):
            print(f"Sending {code} ({rt.CODE_NAMES[code]}): expect {expected[code]}", flush=True)
            end = time.time() + args.seconds
            while time.time() < end:
                link.heartbeat(code)  # repeats every 0.5 s, like the real program
                time.sleep(0.1)
        print("Now sending nothing for 5 s: expect ALL LEDs blinking together after ~3 s", flush=True)
        time.sleep(5)
        print("Sending 0: expect all LEDs OFF", flush=True)
        link.send(0)
        time.sleep(1.5)
        print("Done. If every step matched, the wiring, upload and serial link are all good.")
    except KeyboardInterrupt:
        pass
    finally:
        link.close()


if __name__ == "__main__":
    main()
