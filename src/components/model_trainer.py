import os
import sys
from dataclasses import dataclass

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import evaluate_regression, extract_serializable_params, save_object


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@dataclass
class ModelTrainerConfig:
    trained_model_file_path: str = os.path.join(PROJECT_ROOT, "artifacts", "model.pkl")
    mlruns_path: str = os.path.join(PROJECT_ROOT, "mlruns")
    experiment_name: str = "student-performance-prediction"


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def _configure_mlflow(self) -> None:
        tracking_uri = f"file:{self.model_trainer_config.mlruns_path.replace(os.sep, '/')}"
        os.makedirs(self.model_trainer_config.mlruns_path, exist_ok=True)
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(self.model_trainer_config.experiment_name)

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting training and test input data")
            x_train, y_train, x_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1],
            )

            models = {
                "LinearRegression": LinearRegression(),
                "DecisionTreeRegressor": DecisionTreeRegressor(random_state=42, max_depth=8),
                "RandomForestRegressor": RandomForestRegressor(
                    random_state=42,
                    n_estimators=200,
                    max_depth=12,
                    min_samples_split=2,
                ),
            }

            self._configure_mlflow()

            best_model_name = None
            best_model = None
            best_metrics = None

            for model_name, model in models.items():
                with mlflow.start_run(run_name=model_name):
                    model.fit(x_train, y_train)
                    predictions = model.predict(x_test)
                    metrics = evaluate_regression(y_test, predictions)

                    mlflow.log_param("model_name", model_name)
                    mlflow.log_params(extract_serializable_params(model.get_params()))
                    mlflow.log_metric("r2_score", metrics["r2_score"])
                    mlflow.log_metric("mae", metrics["mae"])
                    mlflow.log_metric("rmse", metrics["rmse"])
                    mlflow.sklearn.log_model(model, artifact_path="model")

                    logging.info("%s metrics: %s", model_name, metrics)

                    if best_metrics is None or metrics["r2_score"] > best_metrics["r2_score"]:
                        best_model_name = model_name
                        best_model = model
                        best_metrics = metrics

            if best_model is None:
                raise CustomException("No suitable model was trained.", sys)

            save_object(self.model_trainer_config.trained_model_file_path, best_model)
            logging.info("Best model saved: %s", best_model_name)

            return {
                "best_model_name": best_model_name,
                "best_metrics": best_metrics,
                "model_path": self.model_trainer_config.trained_model_file_path,
            }
        except Exception as error:
            raise CustomException(error, sys) from error
