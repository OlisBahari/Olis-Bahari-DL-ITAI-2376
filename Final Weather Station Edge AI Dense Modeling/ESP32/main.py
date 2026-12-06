#
# Filename......: main.py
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
# Date Modified.: 11/28/2026
# Documentation.: See Design Document
#

import asyncio
import config
import gc
import json
import machine
import time

from sensor import read_sensor
from weather_ai import WeatherAI

LED_HeartBeat = machine.Pin(config.LED_HEARTBEAT_PIN, machine.Pin.OUT)


#
# Heartbeat Task
#
async def heartbeat():
    while True:
        LED_HeartBeat.on()
        await asyncio.sleep(1)
        LED_HeartBeat.off()
        await asyncio.sleep(1)
        

#
# Weather Station Task
#
async def weather():
    # Initialize AI model
    try:
        ai = WeatherAI()
        print("AI model initialized successfully")
    except Exception as e:
        print("Inference unavailable:", e)
        ai = None
    period = config.SAMPLE_SECONDS * 1000
    deadline = time.ticks_ms()
    
    while True:
        now = time.ticks_ms()
        # Check for excessive sampling delay
        if time.ticks_diff(now, deadline) > 5000:
            if ai is not None:
                ai.reset()
            deadline = now
        # Read temperature and humidity
        try:
            sample = read_sensor()
            print("Measurement:", sample)
            # Perform AI inference
            if ai is not None:
                forecast = ai.update(sample)
                if forecast is not None:
                    result = {
                        "minutes": list(range(1, 11)),
                        "temperature_f": [
                            round(v, 2) for v in forecast
                        ]
                    }
                    print("Forecast:", json.dumps(result))
                else:
                    print(
                        "Window:",
                        len(ai.window),
                        "/",
                        config.WINDOW
                    )
        except Exception as e:
            print("Weather or inference error:", e)
            if ai is not None:
                ai.reset()
        # Garbage collection
        gc.collect()
        # Calculate next sampling time
        deadline = time.ticks_add(deadline, period)

        delay = max(
            0,
            time.ticks_diff(deadline, time.ticks_ms())
        )
        await asyncio.sleep_ms(delay)


#
# Main Program
#
async def main():
    print("ESP32-S3 Weather Station")
    print("Dense Neural Network Edge AI")
    print("Free memory:", gc.mem_free())

    # Start heartbeat task
    asyncio.create_task(heartbeat())

    # Start weather station task
    await weather()


#
# Program Entry Point
#
asyncio.run(main())
