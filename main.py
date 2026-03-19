import pandas as pd

from configs.Ytaxi_data_config import data_config
from configs.experiment_config import experiment_config
from dataset.Ytaxidataset import YtaxiDataset
from model.basis_function_processor import BasisFunctionProcessor
from model.linear_regression import LinearRegression
from utils.common_functions import set_seed
from utils.enums import TrainType
from utils.metrics import rmse

set_seed(experiment_config.seed)

def get_solution_via_normal_equation():
    #Gets Linear Regression solution using Normal Equation method
    dataset = YtaxiDataset(data_config)
    train_data = dataset('train')
    valid_data = dataset('valid')

    # Define model parameters
    lin_reg_model = LinearRegression(m=0, experiment_config=experiment_config)
    basis_function_processor = BasisFunctionProcessor(
        experiment_config.basis_function.name, **experiment_config.basis_function.params
    )
    train_features = basis_function_processor.preprocess(train_data['inputs'])

    # Train model
    lin_reg_model.train(TrainType.normal_equation, train_features, train_data['targets'])
    train_predictions = lin_reg_model(train_features)
    train_rmse = rmse(train_data['targets'], train_predictions)

    # Get trained model results on validation set
    valid_features = basis_function_processor.transform(valid_data['inputs'])
    valid_predictions = lin_reg_model(valid_features)
    valid_predictions[valid_predictions < 0] = train_data['targets'].min()
    valid_rmse = rmse(valid_data['targets'], valid_predictions)

    print(f'RMSE for train: {train_rmse}')
    print(f'RMSE for validation: {valid_rmse}')

    # Get trained model results on test set
    test_data = dataset('test')
    test_features = basis_function_processor.transform(test_data['inputs'])
    test_predictions = lin_reg_model(test_features)
    test_predictions[test_predictions < 0] = train_data['targets'].min()

    test_results_df = pd.DataFrame({'id': test_data['index'], 'tip_amount': test_predictions})
    test_results_df.to_csv('Ytest_predictions.csv', index=False)


def get_solution_via_gradient_descent():
    #Gets Linear Regression solution using Gradient Descent
    dataset = YtaxiDataset(data_config)
    train_data = dataset('train')
    valid_data = dataset('valid')

    # Define model parameters
    basis_function_processor = BasisFunctionProcessor(
        experiment_config.basis_function.name, **experiment_config.basis_function.params
    )
    train_features = basis_function_processor.preprocess(train_data['inputs'])
    valid_features = basis_function_processor.transform(valid_data['inputs'])
    lin_reg_model = LinearRegression(m=train_features.shape[1], experiment_config=experiment_config)

    # Train model
    lin_reg_model.train(
        TrainType.gradient_descent, train_features, train_data['targets'], valid_features, valid_data['targets']
    )
    train_predictions = lin_reg_model(train_features)
    train_rmse = rmse(train_data['targets'], train_predictions)

    # Get trained model results on validation set
    valid_predictions = lin_reg_model(valid_features)
    valid_rmse = rmse(valid_data['targets'], valid_predictions)

    print(f'RMSE for train: {train_rmse}')
    print(f'RMSE for validation: {valid_rmse}')

    # Get trained model results on test set
    test_data = dataset('test')
    test_features = basis_function_processor.transform(test_data['inputs'])
    test_predictions = lin_reg_model(test_features)

    test_results_df = pd.DataFrame({'id': test_data['index'], 'tip_amount': test_predictions})
    test_results_df.to_csv('Ytest_predictions.csv', index=False)

def get_linear_regression_solution():
    if experiment_config.train_type == TrainType.normal_equation:
        get_solution_via_normal_equation()
    elif experiment_config.train_type == TrainType.gradient_descent:
        get_solution_via_gradient_descent()

if __name__ == '__main__':
    get_linear_regression_solution()
