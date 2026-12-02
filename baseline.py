"""Categorical Naive Bayes được dùng trong báo cáo buổi 4."""

import numpy as np
import pandas as pd


UNKNOWN = "__unknown__"


def fit_baseline(x_train: pd.DataFrame, y_train: pd.Series) -> dict:
    model = {}
    alpha = 1
    levels_by_column = {column: x_train[column].unique() for column in x_train}
    for label in (0, 1):
        rows = x_train.loc[y_train.eq(label)]
        columns = {}
        for column, levels in levels_by_column.items():
            counts = rows[column].value_counts()
            total = len(rows) + alpha * (len(levels) + 1)
            columns[column] = {
                level: float(np.log((counts.get(level, 0) + alpha) / total))
                for level in levels
            }
            columns[column][UNKNOWN] = float(np.log(alpha / total))
        model[label] = (float(np.log(len(rows) / len(y_train))), columns)
    return model


def predict_baseline(model: dict, x_test: pd.DataFrame) -> np.ndarray:
    log_scores = {}
    for label, (log_prior, columns) in model.items():
        scores = np.full(len(x_test), log_prior, dtype=float)
        for column, levels in columns.items():
            scores += x_test[column].map(levels).fillna(levels[UNKNOWN]).to_numpy()
        log_scores[label] = scores

    log_odds = log_scores[1] - log_scores[0]
    probability_e = np.exp(-np.logaddexp(0, -log_odds))
    return (probability_e >= 0.5).astype(int)
