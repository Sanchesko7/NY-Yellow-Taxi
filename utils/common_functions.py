import os
import pickle
import random
from typing import Union

import numpy as np
import pandas as pd


def write_file(file, path):

    extension = os.path.splitext(path)[1]
    if extension == '.pickle':
        with open(path, 'wb') as f:
            pickle.dump(file, f)
    else:
        print(f'Unknown extension: {extension}')


def read_file(path):

    extension = os.path.splitext(path)[1]
    try:
        if extension == '.pickle':
            with open(path, 'rb') as f:
                file = pickle.load(f)
        else:
            print(f'Unknown extension: {extension}')
            return None
    except FileNotFoundError:
        print(f'File {path} not found')
        return None
    return file


def read_dataframe_file(path_to_file: str) -> Union[pd.DataFrame, None]:

    if path_to_file.endswith('csv'):
        return pd.read_csv(path_to_file)
    elif path_to_file.endswith('pickle'):
        return pd.read_pickle(path_to_file)
    elif path_to_file.endswith('.parquet'):
        return pd.read_parquet(path_to_file, engine='pyarrow')
    else:
        raise ValueError("Unsupported file format. Only '.csv', '.pickle' and '.parquet' formats are supported.")


def set_seed(seed: int):

    random.seed(seed)
    np.random.seed(seed)
