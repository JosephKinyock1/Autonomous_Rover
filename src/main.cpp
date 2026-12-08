

#include <Arduino.h>

// ======================================
// L298N Driver #1 - Front Motors
// ======================================

// Motor 1 - Front Left
const int M1_IN1 = 7;
const int M1_IN2 = 8;

// Motor 2 - Front Right
const int M2_IN1 = 9;
const int M2_IN2 = 10;

// ======================================
// L298N Driver #2 - Rear Motors
// ======================================

// Motor 3 - Rear Left
const int M3_IN1 = 2;
const int M3_IN2 = 3;

// Motor 4 - Rear Right
const int M4_IN1 = 4;
const int M4_IN2 = 5;

// ======================================
// Motor Configuration
// ======================================

const int motorPins[4][2] = {
    {M1_IN1, M1_IN2},
    {M2_IN1, M2_IN2},
    {M3_IN1, M3_IN2},
    {M4_IN1, M4_IN2}
};

// Keep calibrated motor polarity unchanged
const int forwardSign[4] = {-1, 1, -1, 1};

// Serial communication watchdog
const unsigned long TIMEOUT = 500;
unsigned long lastCommandTime = 0;

char currentCommand = 'S';

// ======================================
// Individual Motor Control
// ======================================

void setMotor(int motor, int direction) {

    direction *= forwardSign[motor];

    int pin1 = motorPins[motor][0];
    int pin2 = motorPins[motor][1];

    if (direction == 1) {
        digitalWrite(pin1, HIGH);
        digitalWrite(pin2, LOW);
    }
    else if (direction == -1) {
        digitalWrite(pin1, LOW);
        digitalWrite(pin2, HIGH);
    }
    else {
        digitalWrite(pin1, LOW);
        digitalWrite(pin2, LOW);
    }
}

// ======================================
// Four-Motor Movement Control
// ======================================

void drive(char command) {

    int directions[4] = {0, 0, 0, 0};

    switch (command) {

        case 'F': // Forward - corrected
            directions[0] = -1;
            directions[1] = -1;
            directions[2] = -1;
            directions[3] = -1;
            break;

        case 'B': // Backward - corrected
            directions[0] = 1;
            directions[1] = 1;
            directions[2] = 1;
            directions[3] = 1;
            break;

        case 'L': // Turn Left - unchanged
            directions[0] = -1;
            directions[1] = 1;
            directions[2] = -1;
            directions[3] = 1;
            break;

        case 'R': // Turn Right - unchanged
            directions[0] = 1;
            directions[1] = -1;
            directions[2] = 1;
            directions[3] = -1;
            break;

        case 'S': // Stop
        default:
            break;
    }

    for (int i = 0; i < 4; i++) {
        setMotor(i, directions[i]);
    }
}

// ======================================
// Arduino Setup
// ======================================

void setup() {

    Serial.begin(115200);

    for (int i = 0; i < 4; i++) {
        pinMode(motorPins[i][0], OUTPUT);
        pinMode(motorPins[i][1], OUTPUT);
    }

    drive('S');

    lastCommandTime = millis();

    Serial.println("Arduino Ready");
    Serial.println("Four Motor Serial Control Active");
}

// ======================================
// Main Loop
// ======================================

void loop() {

    while (Serial.available() > 0) {

        char command = Serial.read();

        if (command == '\n' || command == '\r') {
            continue;
        }

        if (
            command == 'F' ||
            command == 'B' ||
            command == 'L' ||
            command == 'R' ||
            command == 'S'
        ) {

            drive(command);

            currentCommand = command;
            lastCommandTime = millis();

            Serial.print("Received: ");
            Serial.println(command);
        }
    }

    // Stop motors if communication is lost
    if (
        currentCommand != 'S' &&
        millis() - lastCommandTime > TIMEOUT
    ) {

        drive('S');
        currentCommand = 'S';

        Serial.println("Timeout: STOP");
    }
}
