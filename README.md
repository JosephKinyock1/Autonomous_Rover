# Autonomous Rover

I built a four-wheel rover that follows a path using a Raspberry Pi camera, a convolutional neural network (CNN), and an Arduino Uno. I collected the training data by driving the rover manually. During the final demonstration, it completed the drive autonomously.


## Driving Demo
https://github.com/user-attachments/assets/e60991e6-95de-44b6-ba16-2e7ccdded33c





## How it drives

The Raspberry Pi runs the trained model on camera frames and sends movement commands to the Arduino over USB serial. The Arduino controls all four motors through two L298N drivers. If more than 500 milliseconds pass without a valid command, the Arduino stops the motors.

## Explore the project

- [Autonomous driving script](pi/autonomous.py)
- [Arduino motor-control firmware](src/main.cpp)
- [CNN training script](train_cnn.py)
- [Training data](data/raw/)
- [Model used in the demo](models/v3/rover_cnn.onnx)
