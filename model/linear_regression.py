import os
import sys
import warnings
from enum import Enum
import numpy as np

from configs.params_config import params_config
from utils.common_functions import write_file, read_file
from utils.enums import SetType, LoggingParamType, TrainType
from utils.metrics import rmse


class LinearRegression:
    #A class for linear regression model.

    def __init__(self, m: int, experiment_config):

        self.config = experiment_config
        self.weights = np.random.randn(m)
        self.reg_coefficient = 1e-2
        self.num_iterations = 5000
        self.start_iteration = 0

    def _init_params(self, training_type: Enum):
        #Initializes params needed to train model.
        for param_name, param in self.config.params[training_type.name].items():
            setattr(self, param_name, param)

    def _pseudo_inverse_matrix(self, matrix: np.ndarray, reg_coefficient: float) -> np.ndarray:
        #Computes the pseudo-inverse of a matrix using SVD.

        N, M = matrix.shape
        epsilon = sys.float_info.epsilon

        U, S, Vt = np.linalg.svd(matrix, full_matrices=False)
        threshold = epsilon * max(N, M) * np.amax(S)

        S_inv = np.zeros(S.shape)
        mask = S > threshold
        S_inv[mask] = S[mask] / (S[mask] ** 2 + reg_coefficient)
        if self.config.basis_function.params.get('bias', params_config.default.bias):
            S_inv[0] = 1. / S[0]

        pseudo_inverse = np.dot(Vt.T, np.dot(np.diag(S_inv), U.T))
        return pseudo_inverse

    def _compute_weights(self, pseudo_inverse_plan_matrix: np.ndarray, targets: np.ndarray):

        self.weights = pseudo_inverse_plan_matrix @ targets

    def _compute_model_prediction(self, inputs: np.ndarray) -> np.ndarray:

        predictions = inputs @ self.weights
        return predictions


    def _compute_gradient(self, inputs: np.ndarray, targets: np.ndarray) -> np.ndarray:

        gradient = 2 / len(targets) * (inputs.T @ (inputs @ self.weights - targets)) + self.reg_coefficient * self.weights
        return gradient

    def _compute_cost_function(self, inputs: np.ndarray, targets: np.ndarray) -> (np.ndarray, float):

        loss = np.mean((targets - inputs @ self.weights)**2) + self.reg_coefficient * np.sum(self.weights**2)
        return loss

    def _update_weights(self, gradient: np.ndarray):

        learn_rate = self.config.basis_function.params.get('learning_rate', params_config.default.learning_rate)
        self.weights = self.weights - learn_rate * gradient

    def train_normal_equation(self, inputs: np.ndarray, targets: np.ndarray):
        #Trains the model using the normal equation.
        pseudo_inverse_matrix = self._pseudo_inverse_matrix(inputs, self.reg_coefficient)
        self._compute_weights(pseudo_inverse_matrix, targets)

    def train_gradient_descent(self, inputs_train: np.ndarray, targets_train: np.ndarray,
                               inputs_valid: np.ndarray, targets_valid: np.ndarray):
        #Trains the model using gradient descent.

        predictions_valid = self._compute_model_prediction(inputs_valid)
        previous_rmse_valid = best_rmse_valid = rmse(targets_valid, predictions_valid)
        start_stopping = 0

        for iteration in range(self.start_iteration, self.num_iterations):
            print(f"num_of_iter: {iteration}")
            # Compute gradient and make optimization step
            curr_gradient = self._compute_gradient(inputs_train, targets_train)
            self._update_weights(curr_gradient)

            # Calculate loss and metric values
            predictions_train = self._compute_model_prediction(inputs_train)
            rmse_train = rmse(targets_train, predictions_train)
            loss_train = self._compute_cost_function(inputs_train, targets_train)
            predictions_valid = self._compute_model_prediction(inputs_valid)
            rmse_valid = rmse(targets_valid, predictions_valid)
            loss_valid = self._compute_cost_function(inputs_valid, targets_valid)

            # Check early stopping
            print(rmse_valid)
            print(previous_rmse_valid)
            if (previous_rmse_valid - rmse_valid < params_config.default.min_delta):
                start_stopping = start_stopping + 1
                if start_stopping > params_config.default.patience:
                    break
            else:
                start_stopping = 0

            # Check best value
            previous_rmse_valid = rmse_valid
            if (previous_rmse_valid < best_rmse_valid):
                best_rmse_valid = previous_rmse_valid
                self.save('best_checkpoint.pickle')

            # Save model if needed
            if iteration % self.config.save_model_iter == 0:
                self.save('curr_checkpoint.pickle')

    def train(self, training_type: Enum, *args):
        #Trains model with respect to the given training type and args.
        self._init_params(training_type)

        if training_type == TrainType.normal_equation:
            self.train_normal_equation(*args)
        elif training_type == TrainType.gradient_descent:
            self.prepare_model(self.config)
            self.train_gradient_descent(*args)
        else:
            warnings.warn(f"No such training type '{training_type.name}'. Using default function.")
            self.train_normal_equation(*args)

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        #Returns model prediction.
        predictions = self._compute_model_prediction(inputs)
        return predictions

    def save(self, filename: str):
        #Saves trained model.
        filepath = os.path.join(self.config.checkpoints_dir, filename)
        write_file(self.weights, filepath)

    def load(self, filepath: str):
        #Loads trained model.
        self.weights = read_file(filepath)

    def prepare_model(self, experiment_config):
        #Prepares model: initializes start training iteration and loads model state if needed.
        self.start_iteration = 0
        if experiment_config.load_model:
            try:
                self.load(experiment_config.load_model_path)
                print(f"Model loaded successfully from {experiment_config.load_model_path}")
                self.start_iteration = experiment_config.load_model_epoch + 1
            except FileNotFoundError:
                print(f"Model file not found at {experiment_config.load_model_path}. Using init weights.")
            except Exception as e:
                print(f"An error occurred while loading the model: {str(e)}. Using init weight.")
