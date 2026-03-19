import random

import numpy as np
from plotly import graph_objects as go

from configs.Ytaxi_data_config import data_config
from configs.experiment_config import experiment_config
from configs.params_config import params_config
from dataset.Ytaxidataset import YtaxiDataset
from model.basis_function_processor import BasisFunctionProcessor
from model.linear_regression import LinearRegression
from utils.common_functions import set_seed, write_file
from utils.enums import TrainType
from utils.metrics import rmse

set_seed(experiment_config.seed)

def validate_hyperparams():
    # Initialize data
    dataset = YtaxiDataset(data_config)
    train_data = dataset('train')
    valid_data = dataset('valid')

    # Get validation params
    params_range = params_config.validation.params_range[params_config.validation.basis_function_type]
    weights_shape = params_config.validation.weights_shape[params_config.validation.basis_function_type]
    bias = params_config.validation.bias
    best_results = {'rmse_valid': np.inf}

    for _iter in range(params_config.validation.steps_num):
        
        train_feauters_batches = np.array_split(train_data['inputs'], 1)
        train_target_batches = np.array_split(train_data['targets'], 1)
        valid_feauters_batches = np.array_split(valid_data['inputs'], 1)
        valid_target_batches = np.array_split(valid_data['targets'], 1)

        for index in range(1):
            random_params = {param: random.choice(params_range[param]) for param in params_range}

            bas_function_trans = BasisFunctionProcessor(
                params_config.validation.basis_function_type, **random_params
                )
            lin_reg_model = LinearRegression(random_params[weights_shape] + int(bias)
            , experiment_config=experiment_config)
        # Get features
            train_transformed_feauters = bas_function_trans.preprocess(train_feauters_batches[index])
            valid_transformed_feauters = bas_function_trans.transform(valid_feauters_batches[index])

        # Train
            lin_reg_model.train(TrainType.normal_equation, train_transformed_feauters, train_target_batches[index])
            train_predictions = lin_reg_model(train_transformed_feauters)
            train_rmse = rmse(train_target_batches[index], train_predictions)

        # Validate
            valid_predictions = lin_reg_model(valid_transformed_feauters)
            valid_predictions[valid_predictions < 0] = 0
            valid_rmse = rmse(valid_target_batches[index], valid_predictions)

            print(f'Iteration: {_iter}\t'
                f'Batch: {index}\t' 
                f'Train RMSE: {train_rmse}\t'
                f'Validation RMSE: {valid_rmse}\t'
                f'Parameters: {random_params}\n')

            if valid_rmse < best_results['rmse_valid']:
                best_results['rmse_valid'] = valid_rmse
                best_results['params'] = random_params
                best_results['transform'] = bas_function_trans
                best_results['model'] = lin_reg_model
                print(f'Current best RMSE for validation set: {...} (parameters: {random_params})\n')

    print(f'Current best RMSE for validation set: {...} (parameters: {best_results['params']})\n')
    features = best_results['transform'].transform(valid_data['inputs'])
    predictions = best_results['model'](features)
    write_file(best_results, 'best_results.pickle')

    # Plot scatter with predictions vs targets on validation set with best params
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=valid_data['targets'], y=predictions, mode='markers'))
    fig.update_layout(title='Targets vs predictions', xaxis_title='Targets', yaxis_title='Predictions')
    fig.show()

if __name__ == '__main__':
    validate_hyperparams()
