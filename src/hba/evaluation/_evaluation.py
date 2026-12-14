# --- Imports ---
from sklearn.base import clone
from functools import partial
from sklearn.metrics import (
    balanced_accuracy_score, 
    precision_score, 
    brier_score_loss, 
    f1_score, 
    recall_score,
    accuracy_score,
    average_precision_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    fbeta_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
    )
import numpy as np
from typing import Iterable

# --- Constants ---
_EVAL_FUNCS = {
    # --- Accuracy ---
    "accuracy_score": accuracy_score,
    "balanced_accuracy_score": balanced_accuracy_score,
    # --- Precision ---
    "precision_score": precision_score,
    "average_precision_score": average_precision_score,
    # --- Recall ---
    "recall_score": recall_score,
    # --- F1 / Beta ---
    "f1_score": f1_score,
    "fbeta_2_score": partial(fbeta_score, beta=2.0),
    "fbeta_1_score": partial(fbeta_score, beta=1.0),
    "fbeta_0.5_score": partial(fbeta_score, beta=0.5),
    # --- Probability / Calibration Loss ---
    "brier_score_loss": brier_score_loss,
    "log_loss": log_loss,
    # --- Ranking / Discrimination ---
    "roc_auc_score": roc_auc_score,
    # --- Chance-Corrected Agreement & Correlation ---
    "cohen_kappa_score": cohen_kappa_score,
    "matthews_corrcoef": matthews_corrcoef,
    # --- Confusion Matrix & Reports ---
    "confusion_matrix": confusion_matrix,
    # "classification_report": classification_report,
}

# --- Metrics That Need The Positive-Class Probability ---
#> FIX: these must be computed from the probability of the positive class (a 1-d score), 
#     not from hard labels and not from the full (n_samples, 2) probability matrix.
_PROBA_METRICS = frozenset({
    "roc_auc_score",
    "average_precision_score",
    "brier_score_loss",
    "log_loss",
})

# --- Funcs ---
def final_hba_model_evaluation(
        problem: object, 
        best_mask: Iterable, 
        X_train: Iterable, 
        y_train: Iterable, 
        X_test: Iterable, 
        y_test: Iterable
    ) -> np.ndarray:
    # --- Kernel Process ---
    predictions_proba, predictions = _prediction_kernel(
        problem, 
        X_train[:, best_mask], y_train, 
        X_test[:, best_mask])
    # --- Creating Score Dict ---
    masked_model_score = _evaluation(
        y_test, predictions_proba, predictions)
    # --- Return ---
    return masked_model_score

def final_raw_model_evaluation(
        problem: object, 
        X_train: Iterable, 
        y_train: Iterable, 
        X_test: Iterable, 
        y_test: Iterable
    ) -> np.ndarray: 
    # --- Kernel Process ---
    predictions_proba, predictions = _prediction_kernel(
        problem, X_train, y_train, X_test)
    # --- Creating Score Dict ---
    unmasked_model_score = _evaluation(
        y_test, predictions_proba, predictions)
    # --- Return ---
    return unmasked_model_score

def _prediction_kernel(
        problem: object, 
        X_train: Iterable, 
        y_train: Iterable, 
        X_test: Iterable, 
    ) -> tuple[np.ndarray, np.ndarray]:
    # --- Cloning the Models ---
    model = clone(problem.model)
    # --- Fitting the Models ---
    model.fit(
        X_train,
        y_train
    )
    # --- Making Probebality Predictions ---
    predictions_proba = model.predict_proba(
        X_test
    )
    # --- Transforming to Hard Predictions Using Sklearn Method ---
    predictions = model.classes_[np.argmax(predictions_proba, axis=1)]
    # --- Return ---
    return predictions_proba, predictions

def _evaluation(
        y_test: Iterable,
        predictions_proba: Iterable,
        predictions: Iterable,
    ) -> dict:
    # --- Positive-Class Probability ---
    #> FIX: column 1 is the positive class (labels are mapped to {0, 1} in `data/_process.py`).
    predictions_proba = np.asarray(predictions_proba)
    if predictions_proba.ndim != 2 or predictions_proba.shape[1] != 2:
        raise ValueError("Probability-based metrics expect a binary problem (n_samples, 2).")
    positive_proba = predictions_proba[:, 1]
    # --- Result Dict ---
    result_dict = {}
    # --- Calculating Different Score ---
    #> FIX: iterate over `.items()` so `eval_func_name` is a plain string. Keys stay metric names.
    for eval_func_name, eval_func in _EVAL_FUNCS.items():
        # --- Seperating Funcs With Different Inputs ---
        if eval_func_name in _PROBA_METRICS:
            result_dict[eval_func_name] = eval_func(
                y_test,
                positive_proba  #> FIX: was the full (n, 2) matrix -> sklearn ValueError for ROC-AUC / Brier
            )
        # --- Other Evaluations ---
        else:
            result_dict[eval_func_name] = eval_func(
                y_test,
                predictions
            )
    # --- Return ---
    return result_dict