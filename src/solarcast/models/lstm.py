"""LSTM: a small neural network that reads a whole day at once.

LightGBM predicts every hour on its own. The LSTM reads the 24 hours of a day
as one sequence and predicts all 24 together, so it can learn how the hours of
a day belong together. It gets the same features, the same target and the same
walk-forward test as LightGBM, so the results can be compared directly.

A network starts from random numbers, and the start alone moves its error by
about 0.1 points of nMAE. So several networks are trained and averaged.

models/blend.py runs its backtest.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # must be set before the import

import keras
import numpy as np
import pandas as pd

from solarcast.features import TARGET

HOURS = 24
SEED = 42

# Chosen like LightGBM's settings: by walk-forward on Dec 2024 - Nov 2025, the
# 12 months before the test months.
N_NETWORKS = 3  # networks to average, each with another random start
UNITS = 64  # size of the LSTM's memory, in each direction
EPOCHS = 20  # passes through the training data
DROPOUT = 0.2  # share of values randomly hidden while training, against memorising
LEARNING_RATE = 0.002
BATCH_DAYS = 16  # days per training step


@dataclass
class TrainedLSTM:
    """The networks plus the scaling of the training data they expect."""

    networks: list[keras.Model]
    mean: pd.Series
    std: pd.Series


def whole_days(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the missing hours as NaN, so that every UTC day has 24 rows."""
    first, last = frame.index.min().floor("D"), frame.index.max().floor("D")
    return frame.reindex(pd.date_range(first, last + pd.Timedelta(hours=HOURS - 1), freq="h"))


def to_sequences(features: pd.DataFrame, mean: pd.Series, std: pd.Series) -> np.ndarray:
    """Scaled features as an array of shape (days, 24, features).

    Networks need inputs of similar size and can't handle gaps. After scaling,
    0 is the training average, which is a neutral value for a gap.
    """
    scaled = (whole_days(features) - mean) / std
    return scaled.fillna(0).clip(-5, 5).to_numpy("float32").reshape(-1, HOURS, len(mean))


def build_network(n_features: int) -> keras.Model:
    """24 hours of features in, 24 capacity factors out.

    Bidirectional: one LSTM reads the day forwards and one backwards. That is
    no leakage, because the weather forecast covers the whole day in advance.
    """
    network = keras.Sequential(
        [
            keras.Input((HOURS, n_features)),
            keras.layers.Bidirectional(keras.layers.LSTM(UNITS, return_sequences=True)),
            keras.layers.Dropout(DROPOUT),
            keras.layers.Dense(1, activation="sigmoid"),  # between 0 and 1
        ]
    )
    network.compile(keras.optimizers.Adam(LEARNING_RATE), loss="mae")
    return network


def train(data: pd.DataFrame) -> TrainedLSTM:
    """Fit the networks on rows of features plus the target column."""
    features = data.drop(columns=TARGET)
    mean, std = features.mean(), features.std().replace(0, 1)
    x = to_sequences(features, mean, std)
    y = whole_days(data[[TARGET]]).to_numpy("float32").reshape(-1, HOURS, 1)
    known = (~np.isnan(y[..., 0])).astype("float32")  # hours without a target don't count
    y = np.nan_to_num(y)

    networks = []
    for i in range(N_NETWORKS):
        keras.utils.set_random_seed(SEED + i)
        network = build_network(x.shape[2])
        network.fit(x, y, sample_weight=known, epochs=EPOCHS, batch_size=BATCH_DAYS, verbose=0)
        networks.append(network)
    return TrainedLSTM(networks, mean, std)


def predict(model: TrainedLSTM, features: pd.DataFrame) -> pd.Series:
    """Capacity factor for each row: the average of all networks."""
    x = to_sequences(features, model.mean, model.std)
    output = np.mean([network(x, training=False) for network in model.networks], axis=0)
    hours = whole_days(features).index
    return pd.Series(output.reshape(-1), index=hours).reindex(features.index)


def fit_predict(train_data: pd.DataFrame, test_features: pd.DataFrame) -> pd.Series:
    """Train, then predict: the form evaluate.walk_forward() expects."""
    return predict(train(train_data), test_features)
