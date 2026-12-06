
#
# Filename......: test_inference.py
# Project.......: Weather Station Edge AI
# Language......: MicroPython
# Tools..........: Thonny IDE
# Board Select..: ESP32S3 Dev Module
# Actual Board..: ESP32-S3 N16R8 Development Board
# Class.........: ITAI 2376 Deep Learning Artificial Intelligence
# Semester......: Fall 2026
# Class Type....: Face-To-Face
# Instructor....: Viswanatha Rao
# Student.......: Olis Bahari
# Version.......: V1.2
# Date Written..: 11/23/2026
# Date Modified.: 11/25/2026
# Documentation.: See Design Document
#

import os
import json
import math
import time

from dense_inference import DenseModel

MODEL_PATH = "model_weights.json"
TEST_PATH = "test_vector.json"
TOLERANCE = 0.0001


#
# Check if file exists
#
def file_exists(filename):

    try:
        os.stat(filename)
        return True

    except OSError:
        return False


#
# Main program
#
def main():

    print("ESP32-S3 Weather Station")
    print("Dense Neural Network Inference Test")
    print("-----------------------------------")

    # Verify required files
    for filename in (MODEL_PATH, TEST_PATH):

        if not file_exists(filename):
            print("Missing file:", filename)
            print("Available files:", os.listdir())
            return

        print("File found:", filename)

    # Load test vector
    with open(TEST_PATH, "r") as f:
        vector = json.load(f)

    print("Test vector loaded successfully")

    # Load dense neural network model
    model = DenseModel(MODEL_PATH)

    print("Model loaded successfully")

    # Start inference timer
    start_time = time.ticks_us()

    # Execute inference
    predicted = model.predict([vector["input"]])

    # Calculate inference execution time
    elapsed_us = time.ticks_diff(
        time.ticks_us(), start_time
    )

    # Expected output
    expected = vector["expected"]

    # Validate output dimensions
    if len(predicted) != len(expected):
        raise ValueError("Output dimension mismatch")

    if len(expected) == 0:
        raise ValueError("Empty test vector")

    # Validate numerical output
    for a, b in zip(predicted, expected):
        if not math.isfinite(a) or not math.isfinite(b):
            raise ValueError("Invalid numerical output")

    # Calculate maximum absolute error
    error = max(
        abs(a - b)
        for a, b in zip(predicted, expected)
    )

    print("-----------------------------------")
    print("Predicted output:", predicted)
    print("Expected output:", expected)
    print("Maximum absolute normalized error:", error)
    print("Tolerance:", TOLERANCE)
    print("Inference time (us):", elapsed_us)
    print("Inference time (ms):", elapsed_us / 1000)
    print("-----------------------------------")

    # Evaluate test result
    if error < TOLERANCE:
        print("Test Result: PASS")
    else:
        print("Test Result: FAIL")

    assert error < TOLERANCE, "Inference validation failed"


#
# Program entry point
#
if __name__ == "__main__":
    main()
