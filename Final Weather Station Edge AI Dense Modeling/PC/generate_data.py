#
# Filename......: generate_data.py
# Project.......: Weather Station Edge AI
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
# Generate synthetic temperature and humidity
# measurements for neural network training.
#
# Warning:
# Synthetic demonstration data is not evidence
# of real-world weather forecasting accuracy.
#

#
# Import standard Python libraries
#
import csv
import math
import random

from datetime import datetime, timedelta
from pathlib import Path


#
# Directory configuration
#
ROOT = Path(__file__).resolve().parent

OUTPUT_FILE = ROOT / "weather.csv"


#
# Data generation configuration
#
NUMBER_OF_DAYS = 14

MINUTES_PER_DAY = 1440

SAMPLE_MINUTES = 1

TOTAL_SAMPLES = NUMBER_OF_DAYS * MINUTES_PER_DAY

RANDOM_SEED = 42

START_DATE = datetime(2026, 1, 1, 0, 0, 0)


#
# Temperature configuration (Fahrenheit)
#
AVERAGE_TEMPERATURE = 72.0

TEMPERATURE_AMPLITUDE = 6.0

TEMPERATURE_NOISE = 0.15

NOISE_PERSISTENCE = 0.95


#
# Humidity configuration (%)
#
AVERAGE_HUMIDITY = 55.0

HUMIDITY_AMPLITUDE = 9.0

HUMIDITY_NOISE = 1.0


#
# Daily weather cycle configuration
#
PHASE_SHIFT = 1.0


#
# Calculate daily weather cycle
#
def calculate_phase(sample_number):

    phase = (
        2 * math.pi * sample_number
        / MINUTES_PER_DAY
    )

    return phase


#
# Generate correlated temperature noise
#
def generate_noise(previous_noise):

    noise = (
        NOISE_PERSISTENCE * previous_noise
        + random.gauss(0, TEMPERATURE_NOISE)
    )

    return noise


#
# Generate temperature measurement
#
def generate_temperature(phase, noise):

    temperature = (
        AVERAGE_TEMPERATURE
        + TEMPERATURE_AMPLITUDE
        * math.sin(phase - PHASE_SHIFT)
        + noise
    )

    return round(temperature, 2)


#
# Generate humidity measurement
#
def generate_humidity(phase):

    humidity = (
        AVERAGE_HUMIDITY
        - HUMIDITY_AMPLITUDE
        * math.sin(phase - PHASE_SHIFT)
        + random.gauss(0, HUMIDITY_NOISE)
    )

    # Keep humidity within its physical range
    humidity = max(0.0, min(100.0, humidity))

    return round(humidity, 2)


#
# Generate measurement timestamp
#
def generate_timestamp(sample_number):

    timestamp = START_DATE + timedelta(
        minutes=sample_number * SAMPLE_MINUTES
    )

    return timestamp.isoformat()


#
# Generate weather CSV file
#
def generate_weather_file():

    print("Generating synthetic weather data...")

    # Initialize temperature noise
    noise = 0.0

    # Open output CSV file
    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        # Write CSV header
        writer.writerow([
            "timestamp",
            "temperature",
            "humidity"
        ])

        # Generate weather measurements
        for sample_number in range(TOTAL_SAMPLES):

            # Calculate daily weather cycle
            phase = calculate_phase(
                sample_number
            )

            # Generate correlated temperature noise
            noise = generate_noise(
                noise
            )

            # Generate temperature
            temperature = generate_temperature(
                phase,
                noise
            )

            # Generate humidity
            humidity = generate_humidity(
                phase
            )

            # Generate timestamp
            timestamp = generate_timestamp(
                sample_number
            )

            # Write measurement to CSV file
            writer.writerow([
                timestamp,
                temperature,
                humidity
            ])

    print("Weather data generated successfully")


#
# Display generation summary
#
def display_summary():

    print("\n========================================")
    print("Weather Data Generation Summary")
    print("========================================")

    print("Number of days:", NUMBER_OF_DAYS)

    print("Sampling interval (minutes):", SAMPLE_MINUTES)

    print("Total samples:", TOTAL_SAMPLES)

    print("Starting timestamp:", START_DATE)

    print("Average temperature setting (F):",
          AVERAGE_TEMPERATURE)

    print("Average humidity setting (%):",
          AVERAGE_HUMIDITY)

    print("Output file:", OUTPUT_FILE)

    print("========================================")


#
# Main program
#
def main():

    print("========================================")
    print("ESP32-S3 Weather Station Edge AI")
    print("Synthetic Weather Data Generator")
    print("========================================")

    # Configure reproducible random numbers
    random.seed(RANDOM_SEED)

    # Generate synthetic weather measurements
    generate_weather_file()

    # Display generation results
    display_summary()


#
# Program entry point
#
if __name__ == "__main__":

    main()
