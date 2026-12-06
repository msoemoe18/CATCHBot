// robot_receiver.ino  -  Board R (on the robot)
// Waits for wireless commands from Board S and drives the wheels.

#include <WiFi.h>
#include <esp_now.h>

//  wheel:                    1=FL  2=FR  3=BL  4=BR
const int  PWM_PINS[4] = {     23,   21,   18,   16 };
const int  DIR_PINS[4] = {     22,   19,   17,    4 };
const bool FLIP[4]     = {   true, false, true, false };  // from the drive test

const int PWM_FREQ = 20000;
const int PWM_BITS = 8;
const int LED_PIN  = 2;      // blue LED: ON while the robot is moving
const int MAX_MS   = 3000;   // safety: never drive longer than 3 seconds

// The message from Board S (must match the bridge code exactly)
struct Command {
  char cmd;    // 'F', 'B', 'L', 'R', or 'S'
  int  speed;  // 0-255
  int  ms;     // how long to drive, in milliseconds
};

Command incoming;
volatile bool gotCommand = false;
bool moving = false;
unsigned long stopAt = 0;

void setMotor(int wheel, int speed) {
  if (FLIP[wheel]) speed = -speed;
  digitalWrite(DIR_PINS[wheel], speed >= 0 ? HIGH : LOW);
  ledcWrite(PWM_PINS[wheel], abs(speed));
}

void drive(int fl, int fr, int bl, int br) {
  setMotor(0, fl);
  setMotor(1, fr);
  setMotor(2, bl);
  setMotor(3, br);
}

void stopAll() {
  drive(0, 0, 0, 0);
  moving = false;
  digitalWrite(LED_PIN, LOW);
}

// Runs automatically when a wireless message arrives
void onReceive(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
  if (len == sizeof(Command)) {
    memcpy(&incoming, data, sizeof(Command));
    gotCommand = true;
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);

  for (int i = 0; i < 4; i++) {
    pinMode(DIR_PINS[i], OUTPUT);
    ledcAttach(PWM_PINS[i], PWM_FREQ, PWM_BITS);
  }
  stopAll();

  WiFi.mode(WIFI_STA);
  if (esp_now_init() != ESP_OK) {
    Serial.println("ESP-NOW failed to start");
    return;
  }
  esp_now_register_recv_cb(onReceive);
  Serial.println("Robot ready, waiting for commands...");
}

void loop() {
  // 1) A new command arrived: start moving
  if (gotCommand) {
    gotCommand = false;
    Command c = incoming;

    int s  = constrain(c.speed, 0, 255);
    int ms = constrain(c.ms, 0, MAX_MS);
    Serial.printf("Got %c  speed=%d  ms=%d\n", c.cmd, s, ms);

    switch (c.cmd) {
      case 'F': drive( s,  s,  s,  s); break;   // forward
      case 'B': drive(-s, -s, -s, -s); break;   // backward
      case 'L': drive( s, -s, -s,  s); break;   // slide left
      case 'R': drive(-s,  s,  s, -s); break;   // slide right
      default:  stopAll(); return;              // 'S' or anything else = stop
    }

    moving = true;
    digitalWrite(LED_PIN, HIGH);
    stopAt = millis() + ms;
  }

  // 2) Time is up: stop
  if (moving && (long)(millis() - stopAt) >= 0) {
    stopAll();
  }
}