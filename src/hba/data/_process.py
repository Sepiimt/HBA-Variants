# --- Imports ---
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Literal
from sklearn.model_selection import train_test_split

# --- Funcs ---
def process_and_split(
        csv_path: Path | str,
        dataset: Literal["cancer", "ionosphere", "telescope"],
        splits_save_path: Path | str,
        y_column: str | int,
        y_true: str | int,
        y_false: str | int,
        *,
        test_size: float = 0.25,
        random_state: int | None = None,
        shuffle: bool = True,
    ) -> list[np.ndarray]:
    # --- Path Validation ---
    _path_validation(Path(csv_path))
    # --- Processing DF ---
    df = _read_file(Path(csv_path), dataset)
    # --- Determining Y Column Value ---
    y_column: str = (
        df.columns[y_column] 
        if isinstance(y_column, int) 
        else y_column
    )
    # --- Processing DF ---
    df = _delete_excess_column(df) if (dataset == "cancer") else df
    # --- Processing Arrays ---
    y_array = _y_process(
        df, y_column, y_true, y_false,
    )
    x_array = _x_process(df, y_column)
    # --- Splitting ---
    splits = train_test_split(
        x_array, y_array,
        test_size = test_size,
        random_state = random_state,
        shuffle = shuffle
    )
    # --- Saving ---
    _save_splits(Path(splits_save_path), splits)
    # --- Return ---
    return splits

def _path_validation(path: Path) -> None:
    # --- Existence Check ---
    if not path.is_file():
        raise FileNotFoundError(
            "`.csv` file not found!"
        )

def _read_file(path: Path, dataset: str) -> pd.DataFrame:
    if dataset == "ionosphere":
        return pd.read_csv(path, header=None)
    # --- Return ---
    return pd.read_csv(path)

def _delete_excess_column(df: pd.DataFrame) -> pd.DataFrame:
    # --- Return ---
    return df.drop(columns=['Unnamed: 32', "id"], errors='ignore')

def _y_process(
          df: pd.DataFrame, 
          y_column: str,
          y_true: str | int,
          y_false: str | int,
    ) -> np.ndarray:
    # --- Return ---
    return df[y_column].map({y_true: 1, y_false: 0}).to_numpy()

def _x_process(
        df: pd.DataFrame, 
        y_column: str,
    ) -> np.ndarray:
    # --- Return ---
    return df.drop(columns=[y_column], errors='ignore').to_numpy()

def _save_splits(
        path: Path,
        splits: list,
        ) -> None:
    # --- Path Validation ---
    path.mkdir(parents=True, exist_ok=True)
    # --- Iteration ---
    for array, name in zip(
        splits, 
        ["x_train", "x_test", "y_train", "y_test"]):
        # --- Saving ---
        np.save(path / f"{name}.npy", array)
