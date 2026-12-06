#
# Filename......: train_model.py
# Project.......: Weather Station Edge AI
# Model.........: Dense Neural Network
# Language......: Python 3.10
# Tools.........: VS Code / Thonny IDE
# Platform......: Windows 10/11
# Target Board..: ESP32-S3 N16R8 Development Board
# Framework.....: TensorFlow / Keras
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
# Train a dense neural network using 60 minutes
# of temperature and humidity measurements to
# predict temperature for the next 10 minutes.
#

#
# Environment configuration
#
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


#
# Import standard Python libraries
#
import argparse
import json
import time

from pathlib import Path


#
# Import third-party libraries
#
import numpy as np
import pandas as pd
import tensorflow as tf

from export_weights import export


#
# Directory configuration
#
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"


#
# Model configuration
#
FEATURES = ["temperature", "humidity"]

WINDOW = 60
HORIZON = 10

SAMPLE_SECONDS = 60
SAMPLE_INTERVAL = "1min"

EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 8

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

RANDOM_SEED = 42


#
# Parse command-line arguments
#
def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Weather Station Edge AI Training"
    )

    parser.add_argument(
        "csv",
        type=Path,
        help="Weather station CSV input file"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Number of training epochs"
    )

    return parser.parse_args()


#
# Load and preprocess weather data
#
def load_weather_data(csv_path):

    print("\nLoading weather data...")
    print("Input file:", csv_path)

    # Read CSV file
    df = pd.read_csv(csv_path)

    # Standardize column names
    df.columns = df.columns.str.strip().str.lower()

    # Convert timestamp column
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise"
    )

    # Set timestamp as index
    df = df.set_index("timestamp")

    # Sort measurements chronologically
    df = df.sort_index()

    # Select required features
    df = df[FEATURES]

    # Convert measurements to numeric values
    df = df.apply(
        pd.to_numeric,
        errors="raise"
    )

    # Replace invalid numerical values
    df = df.where(np.isfinite(df))

    # Validate humidity range
    invalid_humidity = ~df["humidity"].between(0, 100)

    df.loc[invalid_humidity, "humidity"] = np.nan

    # Calculate one-minute averages
    df = df.resample(SAMPLE_INTERVAL).mean()

    print("Total one-minute records:", len(df))
    print("Missing values:")
    print(df.isna().sum())

    return df


#
# Calculate chronological split boundaries
#
def split_data(raw_data):

    total_records = len(raw_data)

    train_end = int(
        total_records * TRAIN_RATIO
    )

    validation_end = int(
        total_records * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    print("\nDataset distribution")
    print("------------------------------")
    print("Total records:", total_records)
    print("Training records:", train_end)

    print(
        "Validation records:",
        validation_end - train_end
    )

    print(
        "Testing records:",
        total_records - validation_end
    )

    return train_end, validation_end


#
# Calculate normalization parameters
#
def calculate_scaler(training_data):

    # Calculate minimum and maximum values
    minimum = np.nanmin(
        training_data,
        axis=0
    )

    maximum = np.nanmax(
        training_data,
        axis=0
    )

    # Validate normalization parameters
    if not np.isfinite(minimum).all():
        raise ValueError("Invalid training minimum")

    if not np.isfinite(maximum).all():
        raise ValueError("Invalid training maximum")

    # Prevent division by zero
    data_range = np.where(
        maximum > minimum,
        maximum - minimum,
        1
    )

    # Calculate scaling parameters
    scale = 1 / data_range

    offset = -minimum * scale

    print("\nNormalization parameters")
    print("------------------------------")
    print("Minimum:", minimum)
    print("Maximum:", maximum)
    print("Scale:", scale)
    print("Offset:", offset)

    return scale, offset


#
# Normalize weather data
#
def normalize_data(raw_data, scale, offset):

    normalized_data = raw_data * scale + offset

    return normalized_data


#
# Create input and output sliding windows
#
def create_windows(data, start, end):

    inputs = []
    targets = []

    total_window = WINDOW + HORIZON

    # Generate sliding windows
    for i in range(
        start,
        end - total_window + 1
    ):

        # Extract 70 consecutive records
        sample = data[i:i + total_window]

        # Reject incomplete or invalid windows
        if not np.isfinite(sample).all():
            continue

        # First 60 minutes:
        # Temperature and humidity
        input_data = sample[:WINDOW]

        # Next 10 minutes:
        # Temperature only
        target_data = sample[WINDOW:, 0]

        inputs.append(input_data)
        targets.append(target_data)

    # Verify that valid windows exist
    if not inputs:

        raise ValueError(
            "Each chronological split requires "
            "at least 70 consecutive valid minutes. "
            "Collect more weather data."
        )

    # Convert lists to NumPy arrays
    x = np.asarray(inputs, dtype=np.float32)

    y = np.asarray(targets, dtype=np.float32)

    return x, y


#
# Build dense neural network
#
def build_model():

    print("\nBuilding dense neural network...")

    model = tf.keras.Sequential([

        # Input:
        # 60 minutes x 2 features
        tf.keras.Input(
            shape=(WINDOW, len(FEATURES))
        ),

        # Convert 60 x 2 into 120 values
        tf.keras.layers.Flatten(),

        # Hidden layer 1
        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        # Hidden layer 2
        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        # Hidden layer 3
        tf.keras.layers.Dense(
            16,
            activation="relu"
        ),

        # Output layer:
        # Next 10 temperature predictions
        tf.keras.layers.Dense(
            HORIZON,
            activation="linear"
        )
    ])

    # Configure training algorithm
    model.compile(
        optimizer="adam",
        loss="mse"
    )

    # Display model architecture
    model.summary()

    return model


#
# Train neural network
#
def train_model(
    model,
    x_train,
    y_train,
    x_validation,
    y_validation,
    epochs
):

    print("\nStarting model training...")

    # Configure early stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=PATIENCE,
        restore_best_weights=True
    )

    # Record training start time
    start_time = time.perf_counter()

    # Train model
    history = model.fit(

        x_train,
        y_train,

        validation_data=(
            x_validation,
            y_validation
        ),

        epochs=epochs,

        batch_size=BATCH_SIZE,

        callbacks=[
            early_stopping
        ],

        verbose=1
    )

    # Calculate training duration
    elapsed_seconds = (
        time.perf_counter() - start_time
    )

    print("\nTraining completed")
    print("Epochs completed:", len(history.history["loss"]))
    print("Training time (seconds):", round(elapsed_seconds, 2))
    print("Training time (minutes):", round(elapsed_seconds / 60, 2))

    return history


#
# Evaluate trained model
#
def evaluate_model(model, x_test, y_test, scale):

    print("\nEvaluating trained model...")

    # Generate predictions
    predictions = model.predict(
        x_test,
        verbose=0
    )

    # Convert normalized errors to Fahrenheit
    errors = (
        predictions - y_test
    ) / scale[0]

    # Persistence baseline:
    # Assume future temperature remains constant
    last_temperature = x_test[:, -1, 0, None]

    baseline_errors = (
        last_temperature - y_test
    ) / scale[0]

    # Mean absolute error
    mae = np.mean(
        np.abs(errors)
    )

    # Root mean squared error
    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    # Persistence baseline MAE
    persistence_mae = np.mean(
        np.abs(baseline_errors)
    )

    # Store evaluation metrics
    metrics = {

        "mae_f": float(mae),

        "rmse_f": float(rmse),

        "persistence_mae_f": float(
            persistence_mae
        ),

        "test_windows": len(x_test)
    }

    print("\nModel evaluation")
    print("------------------------------")
    print("MAE (F):", round(mae, 4))
    print("RMSE (F):", round(rmse, 4))
    print("Persistence MAE (F):", round(persistence_mae, 4))
    print("Test windows:", len(x_test))

    return predictions, metrics


#
# Save JSON file
#
def save_json(filename, data):

    file_path = OUT / filename

    with open(file_path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4
        )

    print("Saved:", file_path)


#
# Save trained model and export files
#
def save_model_files(
    model,
    scale,
    offset,
    metrics,
    x_test,
    predictions
):

    print("\nSaving model files...")

    # Create output directory
    OUT.mkdir(exist_ok=True)

    # Save complete TensorFlow model
    model_path = OUT / "temperature_model.keras"

    model.save(model_path)

    print("Saved:", model_path)

    # Save normalization parameters
    scaler_data = {

        "features": FEATURES,

        "scale": scale.tolist(),

        "offset": offset.tolist(),

        "sample_seconds": SAMPLE_SECONDS
    }

    save_json(
        "scaler.json",
        scaler_data
    )

    # Save evaluation metrics
    save_json(
        "metrics.json",
        metrics
    )

    # Export dense neural network weights
    # for MicroPython inference
    export(
        model,
        OUT
    )

    # Create reference test vector
    test_vector = {

        "input": x_test[0].tolist(),

        "expected": predictions[0].tolist()
    }

    save_json(
        "test_vector.json",
        test_vector
    )

    print("\nAll model files saved successfully")


#
# Main program
#
def main():

    print("========================================")
    print("ESP32-S3 Weather Station")
    print("Dense Neural Network Training")
    print("TensorFlow / Keras")
    print("========================================")

    # Record total program execution time
    program_start = time.perf_counter()

    # Read command-line arguments
    args = parse_arguments()

    # Configure random seed
    tf.keras.utils.set_random_seed(
        RANDOM_SEED
    )

    # Load weather data
    df = load_weather_data(
        args.csv
    )

    # Convert DataFrame to NumPy array
    raw_data = df.to_numpy(
        dtype=np.float32
    )

    # Calculate dataset split boundaries
    train_end, validation_end = split_data(
        raw_data
    )

    # Calculate normalization parameters
    # using training data only
    scale, offset = calculate_scaler(
        raw_data[:train_end]
    )

    # Normalize complete dataset
    normalized_data = normalize_data(
        raw_data,
        scale,
        offset
    )

    # Create training windows
    x_train, y_train = create_windows(
        normalized_data,
        0,
        train_end
    )

    # Create validation windows
    x_validation, y_validation = create_windows(
        normalized_data,
        train_end,
        validation_end
    )

    # Create testing windows
    x_test, y_test = create_windows(
        normalized_data,
        validation_end,
        len(normalized_data)
    )

    # Display dataset dimensions
    print("\nDataset dimensions")
    print("------------------------------")
    print("Training input:", x_train.shape)
    print("Training output:", y_train.shape)
    print("Validation input:", x_validation.shape)
    print("Validation output:", y_validation.shape)
    print("Testing input:", x_test.shape)
    print("Testing output:", y_test.shape)

    # Build neural network
    model = build_model()

    # Train neural network
    history = train_model(

        model,

        x_train,
        y_train,

        x_validation,
        y_validation,

        args.epochs
    )

    # Evaluate trained neural network
    predictions, metrics = evaluate_model(

        model,

        x_test,
        y_test,

        scale
    )

    # Save trained model and exported files
    save_model_files(model,scale,offset,metrics,x_test, predictions)

    # Calculate total execution time
    elapsed_seconds = (
        time.perf_counter() - program_start
    )

    print("\n========================================")
    print("Training and export completed")
    print("Output directory:", OUT)
    print("Total execution time (s):", round(elapsed_seconds, 2))
    print("Total execution time (min):", round(elapsed_seconds / 60, 2))
    print("========================================")


#
# Program entry point
#
if __name__ == "__main__":
    main()
