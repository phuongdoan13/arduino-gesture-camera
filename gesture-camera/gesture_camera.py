"""Watch the Mac camera, recognize hand gestures and send them to the Arduino.

Run:  .venv/bin/python gesture_camera.py     (press Q in the video window to quit)

Familiar gestures use drawings stored on the Arduino. Any other pose is drawn live
from the finger positions; hold it still and it is remembered in learned_gestures.json.
Press N to name the remembered gesture on screen, or X to forget it.

Video is processed on this Mac and is never saved or uploaded.
"""
import argparse
import math
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import serial
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from serial.tools import list_ports

import hand_art

MODEL = Path(__file__).with_name("gesture_recognizer.task")
LEARNED = Path(__file__).with_name("learned_gestures.json")
BAUD = 115200
LABEL_LENGTH = 16
HOLD_S = 1.5        # hold a new pose this long to remember it
STEADY = 0.12       # how little it may move meanwhile
LIVE_S = 0.2        # redraw an unfamiliar hand this often
HEARTBEAT_S = 0.5  # resend this often so the Arduino knows we are still here

# One-letter codes understood by gesture-display.ino
NO_HAND, UNKNOWN, UWU = "-", "?", "W"
CODES = {
    "Closed_Fist": "F",
    "Open_Palm": "O",
    "Pointing_Up": "U",
    "Thumb_Up": "T",
    "Thumb_Down": "D",
    "Victory": "V",
    "ILoveYou": "L",
}
NAMES = {code: name.replace("_", " ") for name, code in CODES.items()}
NAMES.update({NO_HAND: "No hand", UNKNOWN: "Unknown gesture", UWU: "UwU"})


def is_pointing(hand):
    """True if the index finger is out and most other fingers are curled."""
    wrist = hand[0]

    def extended(tip, middle_joint):
        return math.dist(hand[tip], wrist) > 1.1 * math.dist(hand[middle_joint], wrist)

    others = [extended(12, 10), extended(16, 14), extended(20, 18)]
    return extended(8, 6) and sum(others) <= 1


def is_uwu(hands):
    """True if two index fingers point at each other with the tips close."""
    if len(hands) != 2 or not all(is_pointing(h) for h in hands):
        return False
    a, b = hands
    hand_size = (math.dist(a[0], a[9]) + math.dist(b[0], b[9])) / 2
    if math.dist(a[8], b[8]) > hand_size:
        return False
    ax, ay = a[8][0] - a[5][0], a[8][1] - a[5][1]
    bx, by = b[8][0] - b[5][0], b[8][1] - b[5][1]
    lengths = math.hypot(ax, ay) * math.hypot(bx, by)
    return lengths > 0 and (ax * bx + ay * by) / lengths < -0.5


def classify(result, width, height):
    """Turn a MediaPipe result into a one-letter code."""
    if not result.hand_landmarks:
        return NO_HAND
    hands = [[(p.x * width, p.y * height) for p in h] for h in result.hand_landmarks]
    if is_uwu(hands):
        return UWU
    known = [g[0] for g in result.gestures if g and g[0].category_name in CODES]
    if not known:
        return UNKNOWN
    return CODES[max(known, key=lambda g: g.score).category_name]


def draw_hands(frame, result):
    height, width = frame.shape[:2]
    for hand in result.hand_landmarks:
        for p in hand:
            cv2.circle(frame, (int(p.x * width), int(p.y * height)), 5, (0, 255, 0), -1)


class Steady:
    """Notices when a pose has been held still for HOLD_S."""

    def __init__(self):
        self.pose, self.since = None, 0.0

    def update(self, pose, now):
        if pose is None or self.pose is None or hand_art.distance(pose, self.pose) > STEADY:
            self.pose, self.since = pose, now
        return pose is not None and now - self.since >= HOLD_S


def picture_message(label, picture):
    body = label[:LABEL_LENGTH].center(LABEL_LENGTH).encode("ascii", "replace") + picture
    return body + bytes([sum(body) % 256])


def send_picture(board, label, picture):
    """Ask the Arduino to get ready, then send. Its serial buffer is too small otherwise."""
    board.reset_input_buffer()
    board.write(b"#")
    deadline = time.monotonic() + 0.4
    while time.monotonic() < deadline:
        if b"R" in board.read(16):
            board.write(picture_message(label, picture))
            return True
        time.sleep(0.002)
    return False


def find_port():
    for port in list_ports.comports():
        if "usbmodem" in port.device or "usbserial" in port.device:
            return port.device
    sys.exit("No Arduino found. Plug it in, or pass --port, or use --no-arduino.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", type=int, default=0, help="camera number (try 1 if 0 is wrong)")
    parser.add_argument("--port", help="Arduino serial port (found automatically)")
    parser.add_argument("--no-arduino", action="store_true", help="only show the video window")
    args = parser.parse_args()

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        sys.exit("Cannot open the camera. Allow your terminal app under System Settings > "
                 "Privacy & Security > Camera, restart it, and try again.")

    board = None
    if not args.no_arduino:
        port = args.port or find_port()
        try:
            board = serial.Serial(port, BAUD, timeout=0, write_timeout=1)
        except serial.SerialException as error:
            sys.exit(f"Cannot open {port}: {error}\nClose the Arduino Serial Monitor and try again.")
        print(f"Connected to {port}")
        time.sleep(2)  # the Uno restarts when the port opens

    options = vision.GestureRecognizerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    memory = hand_art.Memory(LEARNED)
    steady = Steady()
    live_picture = None
    naming, typed = None, ""  # id of the gesture being named, and the text so far
    warned = False
    recent = deque(maxlen=7)
    current, last_sent = NO_HAND, 0.0
    start, last_ms = time.monotonic(), -1

    try:
        with vision.GestureRecognizer.create_from_options(options) as recognizer:
            while True:
                ok, frame = camera.read()
                if not ok:
                    sys.exit("The camera stopped sending pictures.")
                height, width = frame.shape[:2]
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                last_ms = max(last_ms + 1, int((time.monotonic() - start) * 1000))
                result = recognizer.recognize_for_video(image, last_ms)

                # Only switch once most recent frames agree, so the screen doesn't flicker.
                # A key is a one-letter code, or the number of a remembered gesture.
                seen = classify(result, width, height)
                pose = None
                if seen == UNKNOWN:
                    hands = hand_art.to_points(result, width, height)
                    live_picture = hand_art.to_bytes(hand_art.draw(hands))
                    pose = hand_art.features(hands)
                    seen = memory.find(pose) or UNKNOWN
                can_learn = seen == UNKNOWN and naming is None and hand_art.in_view(result)
                if steady.update(pose if can_learn else None, time.monotonic()):
                    seen = memory.add(pose, live_picture)
                    recent.clear()
                    recent.extend([seen] * recent.maxlen)
                    print(f"Remembered {memory.items[seen]['name']} (N to name it, X to forget it)")
                recent.append(seen)
                code, votes = Counter(recent).most_common(1)[0]
                changed = code != current and votes >= 4
                if changed:
                    current = code
                learned = memory.items.get(current)
                name = learned["name"] if learned else NAMES[current]
                if changed:
                    print(name)
                now = time.monotonic()
                wait = LIVE_S if current == UNKNOWN else HEARTBEAT_S
                if board and (changed or now - last_sent >= wait):
                    if learned:
                        sent = send_picture(board, name, learned["picture"])
                    elif current == UNKNOWN and live_picture:
                        sent = send_picture(board, "NEW? HOLD STILL", live_picture)
                    else:
                        board.write(f"{current}\n".encode())
                        sent = True
                    if not sent and not warned:
                        print("The Arduino did not accept a picture. Upload the latest gesture-display.ino.")
                        warned = True
                    last_sent = time.monotonic()

                draw_hands(frame, result)
                frame = cv2.flip(frame, 1)  # mirror view
                title = name if naming is None else f"Name: {typed}_"
                cv2.putText(frame, title, (20, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1.6, (0, 255, 0), 3)
                cv2.imshow("Gesture camera (Q to quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if naming is not None:
                    if key in (10, 13):  # Enter
                        if typed.strip():
                            memory.rename(naming, typed.strip())
                            last_sent = 0.0
                        naming = None
                    elif key == 27:  # Esc
                        naming = None
                    elif key in (8, 127):  # Backspace
                        typed = typed[:-1]
                    elif 32 <= key < 127 and len(typed) < LABEL_LENGTH:
                        typed += chr(key).upper()
                elif key in (ord("q"), ord("Q")):
                    break
                elif key in (ord("n"), ord("N")) and learned:
                    naming, typed = current, ""
                elif key in (ord("x"), ord("X")) and learned:
                    print(f"Forgot {name}")
                    memory.forget(current)
                    current = UNKNOWN
                    recent.clear()
    except KeyboardInterrupt:
        pass
    except serial.SerialException as error:
        sys.exit(f"Lost the Arduino: {error}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        if board:
            board.close()


if __name__ == "__main__":
    main()
