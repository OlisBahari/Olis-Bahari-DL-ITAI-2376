#
# Filename......: weather_ai.py
# Project.......: Weather Station Edge AI
# Model.........: Dense Neural Network
# Language......: Micro Python
# Tools.......... Thonny IDE
# Board Select..: ESP32S3 Dev Module
# Actual Board..: ESP32-S3 N16R8 Development Board
# Class.........: ITAI 2376 Deep Learning Artificial Intelligence
# Semester......: Fall 2026
# Class Type....: Face-To-Face
# Instructor....: Viswanatha Rao
# Student.......: Olis Bahari
# Version.......: V1.0
# Date Written..: 11/23/2026
# Date Modified.: 11/25/2026
# Documentation.: See Design Document
#

import json
import config

from dense_inference import DenseModel


class WeatherAI:
    #
    # Constructor
    #
    def __init__(self):

        # Load scaler configuration
        with open(config.SCALER_PATH, "r") as f:
            self.scaler = json.load(f)

        # Validate features
        if self.scaler["features"] != [
            "temperature", "humidity"
        ]:
            raise ValueError("Invalid scaler features")

        # Validate sampling interval
        if self.scaler["sample_seconds"] != \
                config.SAMPLE_SECONDS:

            raise ValueError("Sample interval mismatch")

        # Validate scaling parameters
        if any(v <= 0 for v in self.scaler["scale"]):
            raise ValueError("Invalid scaler")

        # Initialize sliding window
        self.window = []

        # Load dense neural network
        self.engine = DenseModel(
            config.MODEL_PATH
        )

        print("Dense neural network loaded")


    #
    # Reset sliding window
    #
    def reset(self):
        self.window = []


    #
    # Update AI model
    #
    def update(self, sample):
        # Validate sensor measurement
        if not sample.get("valid", False):
            self.reset()
            return None
        s = self.scaler

        # Normalize temperature and humidity
        normalized = [
            sample[k] * s["scale"][i]
            + s["offset"][i]

            for i, k in enumerate(s["features"])
        ]

        # Add new measurement
        self.window.append(normalized)

        # Maintain sliding window
        if len(self.window) > config.WINDOW:

            self.window.pop(0)

        # Wait until window is full
        if len(self.window) < config.WINDOW:

            return None

        # Flatten input window
        inputs = []

        for measurement in self.window:

            inputs.extend(measurement)

        # Perform neural network inference
        prediction = self.engine.predict(inputs)

        # Convert normalized predictions
        # back to temperature in Fahrenheit
        forecast = [
            (v - s["offset"][0]) / s["scale"][0]
            for v in prediction
        ]

        return forecast
