// drive_test.ino
// Drives: forward, backward, slide left, slide right (1 second each), then stops.
// Press the EN button on the ESP32 to run it again.

//  wheel:                  1=FL 2=FR 3=BL 4=BR
const int  PWM_PINS[4] = {   23,  21,  18,  16 };
const int  DIR_PINS[4] = {   22,  19,  17,   4 };
const bool FLIP[4]     = {true,false,true,false}; // reversed from the first version

const int PWM_FREQ   = 20000;
const int PWM_BITS   = 8;     // speed 0-255
const int DRIVE_SPEED = 120;  // medium speed (out of 255)
const int MOVE_TIME   = 1000; // 1 second per move

// Spin one wheel. wheel = 0-3, speed = -255 to 255
void setMotor(int wheel, int speed) {
  if (FLIP[wheel]) speed = -speed;           // fix the mirrored side
  digitalWrite(DIR_PINS[wheel], speed >= 0 ? HIGH : LOW);
  ledcWrite(PWM_PINS[wheel], abs(speed));
}

// Set all 4 wheels at once
void drive(int fl, int fr, int bl, int br) {
  setMotor(0, fl);
  setMotor(1, fr);
  setMotor(2, bl);
  setMotor(3, br);
}

void stopAll()           { drive(0, 0, 0, 0); }
void forward(int s)      { drive( s,  s,  s,  s); }
void backward(int s)     { drive(-s, -s, -s, -s); }
void strafeLeft(int s)   { drive(-s,  s,  s, -s); }  // FL & BR back, FR & BL forward
void strafeRight(int s)  { drive( s, -s, -s,  s); }  // FL & BR forward, FR & BL back

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 4; i++) {
    pinMode(DIR_PINS[i], OUTPUT);
    ledcAttach(PWM_PINS[i], PWM_FREQ, PWM_BITS);
  }
  stopAll();

  Serial.println("Starting in 5 seconds - step back!");
  delay(5000);

  Serial.println("Forward");      forward(DRIVE_SPEED);     delay(MOVE_TIME);
  stopAll(); delay(1000);
  Serial.println("Backward");     backward(DRIVE_SPEED);    delay(MOVE_TIME);
  stopAll(); delay(1000);
  Serial.println("Slide left");   strafeLeft(DRIVE_SPEED);  delay(MOVE_TIME);
  stopAll(); delay(1000);
  Serial.println("Slide right");  strafeRight(DRIVE_SPEED); delay(MOVE_TIME);
  stopAll();

  Serial.println("Done. Press EN to run again.");
}

void loop() {
  // nothing - the test runs once in setup()
}