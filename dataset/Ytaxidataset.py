import os

import pandas as pd
import numpy as np

from utils.common_functions import read_dataframe_file
from utils.enums import SetType
from utils.preprocessing import Preprocessing


class YtaxiDataset:
    #A class for the Yellow taxi dataset. This class reads the data and preprocesses it.

    def __init__(self, config):
        self.config = config

        # Preprocessing class initialization
        self.preprocessing = Preprocessing(config.preprocess_type)

        # Reads the data
        self.data = {}
        for set_type in SetType:
            self.data[set_type.name] = self.dataframe_preprocessing(
                os.path.join(config.path_to_data, config.type[set_type.name]), set_type
            )

    def dataframe_preprocessing(self, path_to_dataframe: str, set_type: SetType) -> dict:
        df = read_dataframe_file(path_to_dataframe)

        df = df.drop_duplicates()

        indexes = df.index
        
        df.drop('VendorID', axis=1, inplace=True)
        df.drop('store_and_fwd_flag', axis=1, inplace=True)
        
        df['travel_minutes'] = (df['tpep_dropoff_datetime'] - df['tpep_pickup_datetime']).dt.total_seconds() / 60
        df['time'] = df['tpep_dropoff_datetime'].dt.hour
        df['month'] = df['tpep_dropoff_datetime'].dt.month
        df.drop('tpep_pickup_datetime', axis=1, inplace=True)
        df.drop('tpep_dropoff_datetime', axis=1, inplace=True)

        df['RatecodeID'] = df['RatecodeID'].astype('Int16')
        df['passenger_count'] = df['passenger_count'].astype('Int16')

        categories = self.config.categories.keys()
        for category in categories:
            df[category] = pd.Categorical(
                df[category], categories=self.config.categories[category], ordered=True)
        df = pd.get_dummies(df)
        
        columns_ohe = [column for column in df.columns if column.startswith(tuple(categories))]
        columns_to_preprocess = [column for column in df.columns if not column in ('tip_amount', *columns_ohe)]
        inputs_ohe = df.loc[:, columns_ohe]
        inputs_ohe = inputs_ohe.to_numpy(dtype='float64')
        inputs_to_preprocess = df.loc[:, columns_to_preprocess].to_numpy(dtype='float64')
        
        if set_type is not SetType.test:
            features = np.hstack([self.preprocessing.train(inputs_to_preprocess), inputs_ohe])
            targets = df['tip_amount'].to_numpy()
        else:
            features = np.hstack([self.preprocessing(inputs_to_preprocess), inputs_ohe])
            targets = df.shape[0]
        
        return {'inputs': features, 'targets': targets, 'index': indexes}

    def __call__(self, set_type: str) -> dict:
        """Returns preprocessed data."""
        return self.data[set_type]
