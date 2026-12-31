// Shows live English speech from the Mac, with a volume meter from the sound sensor.
// speech-to-text/speech_to_text.py sends lines like "0some words": a row number (0-5), then the text.
#include "Arduino_SensorKit.h"

const uint8_t SOUND_PIN = A2;
const uint8_t WIDTH = 16;         // characters per row
const uint8_t TEXT_ROWS = 6;
const uint8_t FIRST_TEXT_ROW = 2; // screen row 0 is the volume meter
const uint8_t SAMPLE_MS = 15;
const int FULL_SCALE = 200;       // lower = more sensitive volume meter

char text[TEXT_ROWS][WIDTH + 1];
bool changed[TEXT_ROWS];

char line[WIDTH + 2];  // the message being received: row number + text
uint8_t lineLength = 0;

void setRow(uint8_t row, const char *words) {
  uint8_t i = 0;
  while (i < WIDTH && words[i]) {
    text[row][i] = words[i];
    i++;
  }
  while (i < WIDTH) {
    text[row][i++] = ' ';  // wipe what was there before
  }
  text[row][WIDTH] = 0;
  changed[row] = true;
}

void readMac() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      line[lineLength] = 0;
      if (lineLength > 0 && line[0] >= '0' && line[0] < '0' + TEXT_ROWS) {
        setRow(line[0] - '0', line + 1);
      }
      lineLength = 0;
    } else if (lineLength < sizeof(line) - 1) {
      line[lineLength++] = c;
    }
  }
}

// Returns how much louder it is than the quiet room, in screen pixels (0-128).
uint8_t readVolume() {
  static float quiet = 1023;
  int peak = 0;
  unsigned long start = millis();
  while (millis() - start < SAMPLE_MS) {
    peak = max(peak, analogRead(SOUND_PIN));
  }
  // Learn the background level: drop to it quickly, rise to it slowly.
  quiet += (peak - quiet) * (peak < quiet ? 0.2 : 0.002);
  return constrain((peak - quiet) * 128 / FULL_SCALE, 0, 128);
}

void drawVolume(uint8_t volume) {
  static uint8_t shown = 255;
  if (volume < shown && shown != 255) {
    volume = max(volume, shown - 12);  // fall smoothly
  }
  if (volume == shown) {
    return;
  }
  shown = volume;
  uint8_t pixels[128];
  for (uint8_t x = 0; x < 128; x++) {
    pixels[x] = x < volume ? 0x7E : 0x18;  // thick bar, then a thin line
  }
  Oled.drawTile(0, 0, 16, pixels);
}

void setup() {
  Serial.begin(9600);  // slow enough that no text is lost while the screen is drawn
  Oled.begin();
  Oled.setFlipMode(true);
  Oled.setFont(u8x8_font_chroma48medium8_r);
  setRow(0, "Waiting for Mac");
}

void loop() {
  readMac();
  drawVolume(readVolume());
  readMac();
  for (uint8_t row = 0; row < TEXT_ROWS; row++) {
    if (changed[row]) {
      changed[row] = false;
      Oled.drawString(0, FIRST_TEXT_ROW + row, text[row]);
      break;  // one row per loop, so messages keep flowing
    }
  }
}
