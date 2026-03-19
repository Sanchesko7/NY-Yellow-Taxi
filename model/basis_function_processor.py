import warnings

import numpy as np

from configs.experiment_config import experiment_config
from configs.params_config import params_config
from utils.preprocessing import Preprocessing

class BasisFunctionProcessor:

    def __init__(self, function_type: str, **kwargs):

        self.function_params = kwargs
        self.basis_function = getattr(self, f'_{function_type}', None)
        self.preprocessing = Preprocessing(experiment_config.basis_function.preprocess_type)

        self.params = {}

        if self.basis_function is None:
            warnings.warn(f"Function type '{function_type}' is not recognized. Using default function.")
            self.basis_function = self._default_function

    def _polynomial(self, x: np.ndarray) -> np.ndarray:

        max_degree = self.function_params.get('max_degree', params_config.default.polynomial_max_degree)
        bias = self.function_params.get('bias', params_config.default.bias)
        transformed_x = []
        for i in range(1, max_degree + 1):
            for j in range(len(x)):
                transformed_x.append(x[j] ** i)
        if bias:
            transformed_x.insert(0, 1)
        return transformed_x

    def _rbf(self, x: np.ndarray, preprocess=False) -> np.ndarray:

        if preprocess:
            n_centers = self.function_params.get('n_centers', params_config.default.rbf_n_centers)
            if n_centers > len(x):
                raise ValueError(f"Number of centers ({n_centers}) is greater than the number of data points ({len(x)})")
            centers = x[np.random.choice(len(x), size=n_centers, replace=False)]
            self.params['centers'] = centers
        else:
            centers = self.params.get('centers', None)
            if centers is None:
                raise ValueError("Centers are not initialized. Please run preprocess with preprocess=True first.")
        
        bandwidth = self.function_params.get('bandwidth', params_config.default.rbf_bandwidth)
        bias = self.function_params.get('bias', params_config.default.bias)
        
        sum_square_x = np.sum(np.square(x), axis=1, keepdims=True)
        sum_square_centers = np.sum(np.square(centers), axis=1)
        dot_product = np.dot(x, centers.T)

        distances_squared = sum_square_x + sum_square_centers - 2 * dot_product
        distances_squared[distances_squared < 0] = 0

        transformed_x = np.exp(-distances_squared / (bandwidth ** 2))

        if bias:
            transformed_x = np.hstack([np.ones((transformed_x.shape[0], 1)), transformed_x])
        return transformed_x

    def _default_function(self, x: np.ndarray) -> np.ndarray:

        bias = self.function_params.get('bias', params_config.default.bias)
        if bias:
            return np.hstack([np.ones((x.shape[0], 1)), x])
        else:
            return x

    def preprocess(self, x: np.ndarray) -> np.ndarray:
        #Makes preprocessing for the chosen basis function if needed.
        if self.basis_function.__name__ == "_rbf":
            transformed_x = self.basis_function(x, preprocess=True)
        else:
            transformed_x = self.basis_function(x)

        if self.function_params.get('bias', params_config.default.bias):
            return np.hstack([transformed_x[:, :1], self.preprocessing.train(transformed_x[:, 1:])])
        else:
            return self.preprocessing.train(transformed_x)

    def transform(self, x: np.ndarray) -> np.ndarray:

        transformed_x = self.basis_function(x)

        if self.function_params.get('bias', params_config.default.bias):
            return np.hstack([transformed_x[:, :1], self.preprocessing(transformed_x[:, 1:])])
        else:
            return self.preprocessing(transformed_x)
