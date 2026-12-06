// wheel_test.ino
// Spins each wheel one at a time: direction 1, stop, direction 2, stop.
// Board 1: wheel 1 = M1, wheel 2 = M2
// Board 2: wheel 3 = M1, wheel 4 = M2

//                      wheel: 1   2   3   4
const int PWM_PINS[4] = {     23, 21, 18, 16 };  // speed pins
const int DIR_PINS[4] = {     22, 19, 17,  4 };  // direction pins

const int PWM_FREQ   = 20000; // 20 kHz (quiet, the motor boards like it)
const int PWM_BITS   = 8;     // speed goes from 0 to 255
const int TEST_SPEED = 100;   // gentle test speed (out of 255)

// Spin one wheel. wheel = 0 to 3, speed = -255 to 255 (minus = other direction)
void setMotor(int wheel, int speed) {
  if (speed >= 0) {
    digitalWrite(DIR_PINS[wheel], HIGH);
  } else {
    digitalWrite(DIR_PINS[wheel], LOW);
  }
  ledcWrite(PWM_PINS[wheel], abs(speed));
}

// Stop all 4 wheels
void stopAll() {
  for (int i = 0; i < 4; i++) {
    ledcWrite(PWM_PINS[i], 0);
  }
}

void setup() {
  Serial.begin(115200);

  for (int i = 0; i < 4; i++) {
    pinMode(DIR_PINS[i], OUTPUT);
    digitalWrite(DIR_PINS[i], LOW);
    ledcAttach(PWM_PINS[i], PWM_FREQ, PWM_BITS);
    ledcWrite(PWM_PINS[i], 0);   // start stopped
  }

  Serial.println("Wheel test starting in 3 seconds...");
  delay(3000);
}

void loop() {
  for (int i = 0; i < 4; i++) {
    Serial.printf("Wheel %d: direction 1\n", i + 1);
    setMotor(i, TEST_SPEED);
    delay(1500);
    stopAll();
    delay(500);

    Serial.printf("Wheel %d: direction 2\n", i + 1);
    setMotor(i, -TEST_SPEED);
    delay(1500);
    stopAll();
    delay(1000);
  }

  Serial.println("--- all 4 done, repeating in 3 seconds ---");
  delay(3000);
}