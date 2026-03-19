import numpy as np


def mse(targets: np.ndarray, predictions: np.ndarray):

    return np.mean((targets - predictions) ** 2)

