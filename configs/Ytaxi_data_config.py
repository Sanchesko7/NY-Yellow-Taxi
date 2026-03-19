import os

from easydict import EasyDict

from utils.enums import PreprocessingType

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))

data_config = EasyDict()
data_config.path_to_data = os.path.join(ROOT_DIR, 'data')
data_config.type = {
    'train': 'yellow_tripdata_train.parquet',
    'valid': 'yellow_tripdata_valid.parquet',
    'test': 'yellow_tripdata_test.parquet'
}

data_config.preprocess_type = PreprocessingType.identical
data_config.categories = {
    'passenger_count': [str(i) for i in range(9)],
    'RatecodeID': ['1', '2', '3', '4', '5', '99'],
    'PULocationID': [str(i) for i in range(1,266)],
    'DOLocationID': [str(i) for i in range(1,266)],
    'time': [str(i) for i in range(24)],
    'month': [str(i) for i in range(1,13)],
}

