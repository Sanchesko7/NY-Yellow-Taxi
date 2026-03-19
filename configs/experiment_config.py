import os

from easydict import EasyDict

from utils.enums import PreprocessingType
from utils.enums import TrainType

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))

experiment_config = EasyDict()
experiment_config.seed = 0
experiment_config.logs_dir = os.path.join(ROOT_DIR, 'experiment_logs')
experiment_config.loss_name = 'MSE'
experiment_config.metric_name = 'RMSE'
experiment_config.experiment_name = 'vanilla_linear_regression'
experiment_config.params_dir = os.path.join(experiment_config.logs_dir, experiment_config.experiment_name, 'params')
experiment_config.plots_dir = os.path.join(experiment_config.logs_dir, experiment_config.experiment_name, 'plots')
experiment_config.checkpoints_dir = os.path.join(
    experiment_config.logs_dir, experiment_config.experiment_name, 'checkpoints'
)
experiment_config.save_model_iter = 50
experiment_config.load_model = False
experiment_config.load_model_epoch = -1
experiment_config.load_model_path = os.path.join(
    experiment_config.checkpoints_dir, f'checkpoint_{experiment_config.load_model_epoch}.pickle'
)
experiment_config.train_type = TrainType.normal_equation
experiment_config.params = {
    TrainType.gradient_descent.name: {'learning_rate': 5.0, 'num_iterations': 5000, 'reg_coefficient': 1e-1},
    TrainType.normal_equation.name: {'reg_coefficient': 1e-1}
}

experiment_config.basis_function = EasyDict()
experiment_config.basis_function.name = 'rbf'  # From ('rbf', 'default_function')
experiment_config.basis_function.params = {'n_centers': 209, 'bandwidth': 75.75, 'bias': True}  # For 'rbf' can be {'n_centers': 1000, 'bandwidth': 1, 'bias': True}
experiment_config.basis_function.preprocess_type = PreprocessingType.identical

