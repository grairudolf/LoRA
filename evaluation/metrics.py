from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score


def classification_metrics(preds: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    return {"accuracy": float(accuracy_score(labels, preds))}
