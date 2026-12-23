import numpy as np

from dataset import validate_inputs

def predict(model, frame):
    return np.clip(model.predict(validate_inputs(frame)), 0, 20)
