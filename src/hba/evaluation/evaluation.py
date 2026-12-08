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
    # --- Result Dict ---
    result_dict = {}
    # --- Calculating Different Score ---
    for eval_func_name, eval_func in zip(_EVAL_FUNCS.items(), _EVAL_FUNCS.values()):
        # --- Criteria for Iteration ---
        prob_for_pred = (
            eval_func_name == "roc_auc_score" or 
            eval_func_name == "log_loss" or
            eval_func_name == "brier_score_loss"
            )
        # --- Seperating Funcs With Different Inputs ---
        if prob_for_pred:
            result_dict[eval_func_name] = eval_func(
                y_test,
                predictions_proba
            )
        # --- Other Evaluations ---
        else:
            result_dict[eval_func_name] = eval_func(
                y_test,
                predictions
            )
    # --- Return ---
    return result_dict