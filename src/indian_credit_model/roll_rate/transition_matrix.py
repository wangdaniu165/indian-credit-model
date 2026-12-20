"""Roll-rate (Markov) transition-matrix estimation and roll-forward."""
import numpy as np
import pandas as pd

from indian_credit_model.data_structures import DelinquencyState, TransitionMatrix


def estimate_transition_matrix(panel: pd.DataFrame) -> TransitionMatrix:
    n_states = len(DelinquencyState)
    counts = np.zeros((n_states, n_states))
    for _, grp in panel.sort_values("month").groupby("loan_id", sort=False):
        states = grp["state"].to_numpy()
        for i in range(len(states) - 1):
            counts[states[i], states[i + 1]] += 1

    matrix = np.zeros((n_states, n_states))
    for i in range(n_states):
        row_sum = counts[i].sum()
        if row_sum > 0:
            matrix[i] = counts[i] / row_sum
        else:
            matrix[i, i] = 1.0  # unobserved states treated as self-looping

    return TransitionMatrix(matrix=matrix, states=[s.name for s in DelinquencyState])


def roll_forward(matrix: np.ndarray, initial: np.ndarray, horizon: int) -> np.ndarray:
    n_states = matrix.shape[0]
    dist = np.zeros((horizon + 1, n_states))
    dist[0] = initial
    cur = initial.astype(float)
    for t in range(1, horizon + 1):
        cur = cur @ matrix
        dist[t] = cur
    return dist
