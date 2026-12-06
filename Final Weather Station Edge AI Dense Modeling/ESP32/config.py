#
# Filename......: config.py
# Project.......: Weather Station Edge AI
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
# Date Modified.: 11/26/2026
# Documentation.: See Design Document
#

# Sensor 
DHT_PIN=1

# LED
LED_HEARTBEAT_PIN=40
LED_FAULT_PIN=39
LED_MODELING_PIN=38

LED_ACTIVE_HIGH=True

SAMPLE_SECONDS=60
WINDOW=60
TEMPERATURE_INDEX=0

MODEL_PATH='model_weights.json'
SCALER_PATH='scaler.json'
