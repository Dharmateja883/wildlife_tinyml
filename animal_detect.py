from time import time

import numpy as np


def predict_animal(feature, model):
    prediction = model.predict(feature)
    proba = model.predict_proba(feature)
    confidence = np.max(proba) * 100
    animal = prediction[0]
    if confidence < 60:
        animal = "Unknown (Not a footprint)"
    return animal, round(confidence, 2)