#
# Filename......: sensor.py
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


import machine, dht, math
import config

sensor=dht.DHT22(machine.Pin(config.DHT_PIN))


def read_sensor():
    try:
        sensor.measure(); c=sensor.temperature(); h=sensor.humidity()
        if not math.isfinite(c) or not math.isfinite(h) or not -40<=c<=80 or not 0<=h<=100: raise ValueError('Invalid sensor reading')
        return {'temperature':round(c*1.8+32,2),'humidity':h,'valid':True}
    except (OSError,ValueError) as e:
        print('Sensor error:',e); return {'valid':False}
