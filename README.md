# Arduino gesture camera

A Mac camera watches your hand, recognizes the gesture and shows it on an Arduino OLED screen.

- `gesture-camera/`: Python script that runs on the Mac. It tracks hands with MediaPipe and sends the result over USB.
- `gesture-display/`: sketch for an Arduino Uno with the Arduino Sensor Kit OLED.

## Gestures

Thumb up, thumb down, peace, open palm, fist, point up, "I love you", and UwU (two index fingers pointing at each other).

Any other pose is drawn live from the finger positions. Hold it still for about 1.5 seconds and it is remembered.

## Setup

1. Install the `Arduino_Sensorkit` library in the Arduino IDE, then upload `gesture-display/gesture-display.ino`.
2. Close the Serial Monitor. Only one program can use the USB port.
3. Run the camera script:

   ```
   cd gesture-camera
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   .venv/bin/python gesture_camera.py
   ```

Options: `--camera 1` for another camera, `--port` to choose the serial port, `--no-arduino` to run without the board.

Keys in the video window: **N** names a remembered gesture, **X** forgets it, **Q** quits.

Video is processed on the Mac and is never saved or uploaded.

## Credits

`gesture_recognizer.task` is Google's [MediaPipe Gesture Recognizer](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer) model.
