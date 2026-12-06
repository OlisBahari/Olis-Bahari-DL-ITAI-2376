#
# Filename......: export_weights.py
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

"""Export Keras Dense weights as output-major rows for MicroPython."""
import json
from pathlib import Path

OUT=Path(__file__).resolve().parent/'output'

def export(model,out):
    layers=[]
    for layer in model.layers:
        if not layer.get_weights(): continue
        w,b=layer.get_weights(); layers.append({'weights':w.T.tolist(),'bias':b.tolist(),'activation':layer.activation.__name__})
    (out/'model_weights.json').write_text(json.dumps({'layers':layers},separators=(',',':')))

if __name__=='__main__':
    import tensorflow as tf
    export(tf.keras.models.load_model(OUT/'temperature_model.keras',compile=False),OUT)
