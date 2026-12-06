
#
# Filename......: test_inference.py
# Project.......: Weather Station Edge AI
# Model.........: Dense Neural Network
# Language......: Python 3.10
# Tools.........: VS Code / Thonny IDE
# Platform......: Windows 10/11
# Target Board..: ESP32-S3 N16R8 Development Board
# Class.........: ITAI 2376 Deep Learning Artificial Intelligence
# Semester......: Fall 2026
# Class Type....: Face-To-Face
# Instructor....: Viswanatha Rao
# Student.......: Olis Bahari
# Version.......: V1.1
# Date Written..: 11/23/2026
# Date Modified.: 11/26/2026
# Documentation.: See Design Document
#
# Description:
# Validate the dense neural network inference engine
# against the TensorFlow reference model on Windows.
#

#
# Import standard Python libraries
#
import sys
import json
import math
import time

from pathlib import Path


#
# Directory configuration
#
ROOT = Path(__file__).resolve().parents[1]

ESP32_DIR = ROOT / "ESP32"

PC_DIR = ROOT / "PC"

OUTPUT_DIR = PC_DIR / "output"


#
# File configuration
#
MODEL_PATH = OUTPUT_DIR / "model_weights.json"

TEST_PATH = OUTPUT_DIR / "test_vector.json"

TOLERANCE = 0.0001


#
# Add ESP32 directory to Python search path
#
sys.path.insert(0, str(ESP32_DIR))


#
# Import dense neural network inference engine
#
from dense_inference import DenseModel


#
# Verify required files
#
def verify_files():
    for file_path in (MODEL_PATH, TEST_PATH):
        if not file_path.is_file():
            raise FileNotFoundError("Required file not found: " + str(file_path))
        print("File found:", file_path)


#
# Load reference test vector
#
def load_test_vector():
    with open(TEST_PATH, "r", encoding="utf-8") as file:
        vector = json.load(file)

    print("Test vector loaded successfully")
    
    return vector


#
# Load dense neural network
#
def load_model():
    model = DenseModel(str(MODEL_PATH))
    print("Dense neural network loaded successfully")
    
    return model


#
# Execute neural network inference
#
def run_inference(model, input_data):

    start_time = time.perf_counter()
    print("----------------------------------------")
    print("Input Data Diagnostic")
    print("----------------------------------------")
    print("Input type:", type(input_data))
    print("Input length:", len(input_data))
    print("First element type:", type(input_data[0]))
    print("First element:", input_data[0])
    print("----------------------------------------")
    # Flatten input data for Dense Neural Network

    if isinstance(input_data[0], (list, tuple)):
        input_data = [
            value
            for row in input_data
            for value in row
        ]

    print("Flattened input length:", len(input_data))

    # Execute inference
    predicted = model.predict(input_data)
    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    return predicted, elapsed_seconds


#
# Calculate maximum absolute error
#
def calculate_error(predicted, expected):

    # Verify output dimensions
    if len(predicted) != len(expected):

        raise ValueError(
            "Output dimension mismatch"
        )

    # Verify output is not empty
    if len(expected) == 0:

        raise ValueError(
            "Empty expected output"
        )

    # Calculate individual prediction errors
    errors = []

    for actual, reference in zip(predicted, expected):

        if not math.isfinite(actual):
            raise ValueError("Invalid predicted value")

        if not math.isfinite(reference):
            raise ValueError("Invalid reference value")

        error = abs(actual - reference)

        errors.append(error)

    return max(errors)


#
# Display inference test results
#
def display_results(
    predicted,
    expected,
    maximum_error,
    elapsed_seconds
):

    print("\nInference Test Results")
    print("=" * 65)

    print(
        f"{'Minute':>8}"
        f"{'Predicted':>18}"
        f"{'Expected':>18}"
        f"{'Error':>18}"
    )

    print("-" * 65)

    for i, (actual, reference) in enumerate(
        zip(predicted, expected),
        start=1
    ):

        error = abs(actual - reference)

        print(
            f"{i:8d}"
            f"{actual:18.8f}"
            f"{reference:18.8f}"
            f"{error:18.8f}"
        )

    print("=" * 65)

    print("Maximum absolute normalized error:", maximum_error)

    print("Tolerance:", TOLERANCE)

    print(
        "Inference time (seconds):",
        round(elapsed_seconds, 6)
    )

    print(
        "Inference time (milliseconds):",
        round(elapsed_seconds * 1000, 6)
    )

    print(
        "Inference time (microseconds):",
        round(elapsed_seconds * 1000000, 2)
    )

    print("-" * 65)

    if maximum_error < TOLERANCE:

        print("Test Result: PASS")

    else:

        print("Test Result: FAIL")

        raise AssertionError(
            "Inference validation failed"
        )

    print("=" * 65)


#
# Main program
#
def main():

    print("=" * 65)
    print("ESP32-S3 Weather Station")
    print("Dense Neural Network Inference Test")
    print("Platform: Windows PC")
    print("=" * 65)

    # Display directory configuration
    print("Project directory:", ROOT)
    print("ESP32 directory:", ESP32_DIR)
    print("Output directory:", OUTPUT_DIR)

    # Verify required files
    verify_files()

    # Load TensorFlow reference test vector
    vector = load_test_vector()

    # Extract input and expected output
    input_data = vector["input"]

    expected = vector["expected"]

    # Load neural network model
    model = load_model()

    # Execute neural network inference
    predicted, elapsed_seconds = run_inference(
        model,
        input_data
    )

    # Calculate maximum absolute error
    maximum_error = calculate_error(
        predicted,
        expected
    )

    # Display test results
    display_results(
        predicted,
        expected,
        maximum_error,
        elapsed_seconds
    )


#
# Program entry point
#
if __name__ == "__main__":

    main()
