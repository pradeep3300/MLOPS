import os
import sys
from typing import Any, Dict

import dill
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.exception import CustomException


def save_object(file_path: str, obj: Any) -> None:
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            dill.dump(obj, file_obj)
    except Exception as error:
        raise CustomException(error, sys) from error


def load_object(file_path: str) -> Any:
    try:
        with open(file_path, "rb") as file_obj:
            return dill.load(file_obj)
    except Exception as error:
        raise CustomException(error, sys) from error


def evaluate_regression(true_values: np.ndarray, predicted_values: np.ndarray) -> Dict[str, float]:
    try:
        mae = mean_absolute_error(true_values, predicted_values)
        rmse = float(np.sqrt(mean_squared_error(true_values, predicted_values)))
        r2 = r2_score(true_values, predicted_values)

        return {
            "mae": float(mae),
            "rmse": rmse,
            "r2_score": float(r2),
        }
    except Exception as error:
        raise CustomException(error, sys) from error


def extract_serializable_params(params: Dict[str, Any]) -> Dict[str, Any]:
    serializable_params = {}
    for key, value in params.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            serializable_params[key] = value
        else:
            serializable_params[key] = str(value)
    return serializable_params
