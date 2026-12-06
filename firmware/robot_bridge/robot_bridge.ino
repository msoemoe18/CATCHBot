// robot_bridge.ino  -  Board S (plugged into the laptop)
// Reads a command typed on the laptop (like "L 500") and sends it to Board R.

#include <WiFi.h>
#include <esp_now.h>

uint8_t broadcastAddress[] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// Must match the robot code exactly
struct Command {
  char cmd;
  int  speed;
  int  ms;
};

const int DEFAULT_SPEED = 150;
const int DEFAULT_MS    = 500;

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);

  if (esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW failed to start");
    return;
  }

  esp_now_peer_info_t peer = {};
  memcpy(peer.peer_addr, broadcastAddress, 6);
  peer.channel = 0;
  peer.encrypt = false;
  if (esp_now_add_peer(&peer) != ESP_OK) {
    Serial.println("Failed to add peer");
    return;
  }

  Serial.println("Bridge ready. Type: F/B/L/R/S  time_ms  [speed]   e.g.  L 500");
}

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() == 0) return;

    Command c;
    c.cmd   = toupper(line.charAt(0));
    c.ms    = DEFAULT_MS;
    c.speed = DEFAULT_SPEED;
    sscanf(line.c_str() + 1, "%d %d", &c.ms, &c.speed);  // read the numbers if given

    if (strchr("FBLRS", c.cmd) == NULL) {
      Serial.println("Unknown command. Use F, B, L, R or S.");
      return;
    }

    esp_err_t result = esp_now_send(broadcastAddress, (uint8_t *)&c, sizeof(c));
    Serial.printf("Sent %c  %d ms  speed %d  -> %s\n",
                  c.cmd, c.ms, c.speed, result == ESP_OK ? "ok" : "error");
  }
}