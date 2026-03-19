import numpy as np

from utils.enums import PreprocessingType


class Preprocessing:

    def __init__(self, preprocess_type: PreprocessingType):
        self.preprocess_type = preprocess_type

        # A dictionary with the following keys and values:
        #    - {'min': min values, 'max': max values} when preprocess_type is PreprocessingType.normalization
        #    - {'mean': mean values, 'std': std values} when preprocess_type is PreprocessingType.standardization
        self.params = {}

        # Select the preprocess function according to self.preprocess_type
        self.preprocess_func = getattr(self, self.preprocess_type.name)

    def normalization(self, x: np.ndarray, init=False) -> np.ndarray:

        if init:
            self.params['min'] = np.min(x, axis=0)
            self.params['max'] = np.max(x, axis=0)

        return -1 + 2 * (x - self.params['min']) / (self.params['max'] - self.params['min'])

    def standardization(self, x: np.ndarray, init=False) -> np.ndarray:

        if init:
            self.params['mean'] = np.mean(x, axis=0)
            self.params['std'] = np.std(x, axis=0)

        return (x - self.params['mean']) / self.params['std']

    def identical(self, x: np.ndarray, init=False) -> np.ndarray:

        self.params['identical'] = True
        return x

    def train(self, x: np.ndarray) -> np.ndarray:

        return self.preprocess_func(x, init=True)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        #Returns preprocessed data
        if len(self.params) == 0:
            raise Exception(f"{self.preprocess_type.name} instance is not trained yet. Please call 'train' first.")
        return self.preprocess_func(x, init=False)
