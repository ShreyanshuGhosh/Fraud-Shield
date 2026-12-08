"""Model-side helpers shared by the training and evaluation stages."""

import numpy as np
from sklearn.metrics import precision_recall_curve


def best_f1_threshold(y_true, y_prob):
    """
    Return the probability threshold that maximises F1 on (y_true, y_prob).

    Use this on a validation set, never on the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision/recall have one more element than thresholds; drop the last.
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(thresholds[int(np.argmax(f1))])


def scale_pos_weight(y):
    """negatives / positives, the usual XGBoost weight for the minority class."""
    y = np.asarray(y)
    pos = int((y == 1).sum())
    if pos == 0:
        raise ValueError("No positive samples in training data")
    return float((y == 0).sum()) / pos
