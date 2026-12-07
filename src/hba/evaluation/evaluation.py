# --- Imports ---
from sklearn.base import clone
from sklearn.metrics import (
    balanced_accuracy_score, precision_score, 
    brier_score_loss, f1_score, recall_score
    )
import numpy as np
from typing import Iterable

# --- Funcs ---
def final_hba_model_evaluation(
        problem: object, 
        best_mask: Iterable, 
        X_train: Iterable, 
        y_train: Iterable, 
        X_test: Iterable, 
        y_test: Iterable
    ) -> np.ndarray:
    # --- Cloning the Models ---
    model = clone(problem.model)
    # --- Fitting the Models ---
    model.fit(
        X_train[:, best_mask],
        y_train
    )
    # --- Making Predictions ---
    predictions = model.predict(
        X_test[:, best_mask]
    )
    # --- Creating Score Dict ---
    masked_model_score = _evaluation(y_test, predictions)
    # --- Return ---
    return masked_model_score

def final_raw_model_evaluation(
        problem: object, 
        X_train: Iterable, 
        y_train: Iterable, 
        X_test: Iterable, 
        y_test: Iterable
    ) -> np.ndarray: 
    # --- Cloning the Models ---
    model = clone(problem.model)
    # --- Fitting the Models ---
    model.fit(
        X_train,
        y_train
    )
    # --- Making Predictions ---
    predictions = model.predict(
        X_test
    )
    # --- Creating Score Dict ---
    unmasked_model_score = _evaluation(y_test, predictions)
    # --- Return ---
    return unmasked_model_score

def _evaluation(
        y_test: Iterable,
        predictions: Iterable,
    ) -> dict:
    # --- Calculating Balanced Accuracy Score ---
    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions
    )
    # --- Calculating Recall ---
    recall = recall_score(
        y_test,
        predictions
    )
    # --- Calculating Precision Score ---
    precision = precision_score(
        y_test,
        predictions
    )
    # --- Calculating Brier Score ---
    brier_score = brier_score_loss(
        y_test,
        predictions
    )
    # --- Calculating F1 Score ---
    f1 = f1_score(
        y_test,
        predictions
    )
    # --- Return ---
    return _results_dict_creator(
        balanced_accuracy = balanced_accuracy,
        recall = recall,
        precision = precision, 
        brier_score = brier_score, 
        f1 = f1
    )

def _results_dict_creator(*args, **kwargs) -> dict:
    return {
        "balanced_accuracy" : kwargs["balanced_accuracy"],
        "precision" : kwargs["precision"],
        "recall" : kwargs["recall"],
        "brier_score" : kwargs["brier_score"],
        "f1" : kwargs["f1"]
    }