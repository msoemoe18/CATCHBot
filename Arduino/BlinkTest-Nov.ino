void setup() {
  pinMode(LED_BUILTIN, OUTPUT); // Sets the built-in LED pin as an output
}

void loop() {
  digitalWrite(LED_BUILTIN, HIGH); // Turns the LED on (5V)
  delay(1000);                     // Waits for 1000 milliseconds (1 second)
  digitalWrite(LED_BUILTIN, LOW);  // Turns the LED off (0V)
  delay(1000);                     // Waits for 1 second
}
