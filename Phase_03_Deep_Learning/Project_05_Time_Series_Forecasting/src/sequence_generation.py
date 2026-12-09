"""Functions for creating sliding-window sequences."""

import numpy as np


def create_sequences(data, window_size):
    """
    Create input sequences and next-step targets.

    Each X sample contains window_size observations.
    Each y sample contains the observation immediately following that window.
    """
    X, y = [], []

    for i in range(len(data) - window_size):
        X.append(data[i:i + window_size])
        y.append(data[i + window_size])

    return np.array(X), np.array(y)
