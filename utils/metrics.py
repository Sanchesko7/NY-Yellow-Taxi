import numpy as np


def rmse(targets: np.ndarray, predictions: np.ndarray):

    return np.sqrt(np.mean((targets - predictions) ** 2))

