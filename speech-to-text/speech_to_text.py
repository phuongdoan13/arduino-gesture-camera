"""Listen to the Mac microphone and show spoken English on the Arduino screen.

Run:  .venv/bin/python speech_to_text.py     (press Ctrl+C to quit)

Speech is recognized on this Mac. Audio is never saved or uploaded.
"""
import argparse
import queue
import sys
import textwrap
import time
import unicodedata
import warnings

import numpy as np
import serial
import sounddevice as sd
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
from serial.tools import list_ports

# NumPy on Apple Silicon can print false alarms about matmul; the results are correct.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

RATE = 16000
BAUD = 9600
WIDTH, ROWS = 16, 6
PAUSE_S = 0.8          # a pause this long ends the sentence
LONGEST_S = 15         # start a new sentence after this much talking anyway
KEEP_S = 0.5           # audio kept from before you start talking
VAD = VadOptions(min_silence_duration_ms=300)


class Listener:
    """Turns a stream of audio into finished sentences plus the one in progress."""

    def __init__(self, model_name):
        self.model = WhisperModel(model_name, device="cpu", compute_type="int8")
        self.audio = np.zeros(0, np.float32)

    def feed(self, samples):
        """Add audio. Returns (words, finished)."""
        self.audio = np.concatenate([self.audio, samples])
        speech = get_speech_timestamps(self.audio, VAD)
        if not speech:
            self.audio = self.audio[-int(KEEP_S * RATE):]
            return "", False
        silence = (len(self.audio) - speech[-1]["end"]) / RATE
        finished = silence >= PAUSE_S or len(self.audio) >= LONGEST_S * RATE
        start = max(0, speech[0]["start"] - int(KEEP_S * RATE))
        segments, _ = self.model.transcribe(
            self.audio[start:], language="en", beam_size=5 if finished else 1,
            condition_on_previous_text=False, without_timestamps=True)
        words = " ".join(s.text.strip() for s in segments if s.no_speech_prob < 0.8).strip()
        if finished:
            self.audio = np.zeros(0, np.float32)
        return words, finished


def screen_rows(words):
    """The last ROWS lines of text, using only characters the screen has."""
    words = words.translate(str.maketrans("‘’“”–—", "''\"\"--"))
    plain = unicodedata.normalize("NFKD", words).encode("ascii", "ignore").decode()
    rows = textwrap.wrap(plain, WIDTH)[-ROWS:]
    return rows + [""] * (ROWS - len(rows))


class Screen:
    def __init__(self, port):
        self.board = serial.Serial(port, BAUD, write_timeout=2)
        time.sleep(2)  # the Uno restarts when the port opens
        self.rows = [None] * ROWS

    def show(self, words):
        for i, row in enumerate(screen_rows(words)):
            if row != self.rows[i]:
                self.board.write(f"{i}{row}\n".encode())
                self.rows[i] = row


def find_port():
    for port in list_ports.comports():
        if "usbmodem" in port.device or "usbserial" in port.device:
            return port.device
    sys.exit("No Arduino found. Plug it in, or pass --port, or use --no-arduino.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="base.en",
                        help="tiny.en (fastest), base.en, small.en (most accurate of the three)")
    parser.add_argument("--mic", type=int, help="microphone number, from --list-mics")
    parser.add_argument("--list-mics", action="store_true", help="show the microphones and quit")
    parser.add_argument("--port", help="Arduino serial port (found automatically)")
    parser.add_argument("--no-arduino", action="store_true", help="only print in the terminal")
    args = parser.parse_args()
    if args.list_mics:
        for i, device in enumerate(sd.query_devices()):
            if device["max_input_channels"]:
                print(i, device["name"])
        return

    screen = None
    if not args.no_arduino:
        port = args.port or find_port()
        try:
            screen = Screen(port)
        except serial.SerialException as error:
            sys.exit(f"Cannot open {port}: {error}\nClose the Serial Monitor or gesture script and try again.")
        print(f"Connected to {port}")
        screen.show("Loading...")

    print("Loading the speech model (downloaded the first time)...")
    listener = Listener(args.model)
    chunks = queue.Queue()
    history, heard_sound, warned = "", False, False
    try:
        with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", device=args.mic,
                            blocksize=RATE // 10,
                            callback=lambda data, *_: chunks.put(data[:, 0].copy())):
            print("Listening. Speak English; press Ctrl+C to quit.")
            if screen:
                screen.show("Listening...")
            started = time.monotonic()
            while True:
                parts = [chunks.get() for _ in range(4)]  # at least 0.4 s
                while not chunks.empty():
                    parts.append(chunks.get())
                samples = np.concatenate(parts)
                heard_sound = heard_sound or bool(samples.any())
                if not heard_sound and not warned and time.monotonic() - started > 3:
                    print("The microphone is silent. Allow your terminal app under System Settings > "
                          "Privacy & Security > Microphone, restart it, and try again.")
                    warned = True
                words, finished = listener.feed(samples)
                if not words:
                    continue
                if screen:
                    screen.show(f"{history} {words}")
                if finished:
                    print(words)
                    history = f"{history} {words}"[-300:]
    except KeyboardInterrupt:
        print()
    except sd.PortAudioError as error:
        sys.exit(f"Cannot use the microphone: {error}")
    except serial.SerialException as error:
        sys.exit(f"Lost the Arduino: {error}")
    finally:
        if screen:
            try:
                screen.show("Stopped")
                screen.board.flush()
                screen.board.close()
            except serial.SerialException:
                pass


if __name__ == "__main__":
    main()
