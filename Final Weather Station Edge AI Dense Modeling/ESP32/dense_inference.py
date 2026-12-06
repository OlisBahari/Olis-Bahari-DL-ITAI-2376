#
# Filename......: dense_inference.py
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
# Date Modified.: 11/26/2026
# Documentation.: See Design Document
#

import json


class DenseModel:

    def __init__(self, model_path):
        with open(model_path, "r") as f:
            model = json.load(f)
        self.layers = model["layers"]
        print("Number of layers:", len(self.layers))


    def relu(self, value):
        return max(0.0, value)


    def dense(self, inputs, weights, biases):
        print("=" * 50)
        print("Dense Layer Diagnostic")
        print("=" * 50)

        print("Input length:", len(inputs))
        print("Weight rows:", len(weights))
        print("Weight columns:", len(weights[0]))

        print("=" * 50)
        outputs = []
        for j in range(len(biases)):
            value = biases[j]
            for i in range(len(inputs)):
                value += inputs[i] * weights[j][i]
            outputs.append(value)
        return outputs


    def predict(self, inputs):
        x = inputs
        for layer in self.layers:
            x = self.dense(
                x,
                layer["weights"],
                layer["biases"] if "biases" in layer else layer["bias"]
            )
            activation = layer["activation"]

            if activation == "relu":
                x = [self.relu(v) for v in x]
            elif activation == "linear":
                pass
            else:
                raise ValueError(
                    "Unsupported activation: "
                    + activation
                )
        return x
