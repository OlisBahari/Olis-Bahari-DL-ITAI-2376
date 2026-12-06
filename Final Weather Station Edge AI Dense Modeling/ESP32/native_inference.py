#
# Filename......: native_inference.py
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
import math


class Model:
    
    def __init__(self,path):
        with open(path) as f: self.layers=json.load(f)['layers']
        size=120
        for layer in self.layers:
            w,b=layer['weights'],layer['bias']
            if len(w)!=len(b) or not w or any(len(row)!=size for row in w): raise ValueError('Invalid weight dimensions')
            if layer['activation'] not in ('relu','linear'): raise ValueError('Unsupported activation')
            size=len(b)
        if size!=10: raise ValueError('Expected ten outputs')
    
    def predict(self,batch):
        if len(batch)!=1 or len(batch[0])!=60 or any(len(row)!=2 for row in batch[0]): raise ValueError('Expected [1,60,2]')
        x=[v for row in batch[0] for v in row]
        for layer in self.layers:
            result=[]
            for weights,bias in zip(layer['weights'],layer['bias']):
                v=bias
                for i in range(len(x)): v+=weights[i]*x[i]
                if layer['activation']=='relu': v=max(0,v)
                result.append(v)
            x=result
        if not all(math.isfinite(v) for v in x): raise ValueError('Nonfinite prediction')
        return x
