import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.exception import CustomException
from src.logger import logging


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


@dataclass
class DataIngestionConfig:
    dataset_path: str = os.path.join(PROJECT_ROOT, "data", "students.csv")
    train_data_path: str = os.path.join(PROJECT_ROOT, "artifacts", "train.csv")
    test_data_path: str = os.path.join(PROJECT_ROOT, "artifacts", "test.csv")
    raw_data_path: str = os.path.join(PROJECT_ROOT, "artifacts", "raw.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def _create_sample_dataset(self) -> None:
        rng = np.random.default_rng(42)
        total_rows = 160

        gender = rng.choice(["female", "male"], total_rows)
        race_ethnicity = rng.choice(
            ["group A", "group B", "group C", "group D", "group E"], total_rows
        )
        parental_education = rng.choice(
            [
                "some high school",
                "high school",
                "some college",
                "associate's degree",
                "bachelor's degree",
                "master's degree",
            ],
            total_rows,
        )
        lunch = rng.choice(["standard", "free/reduced"], total_rows, p=[0.68, 0.32])
        test_preparation_course = rng.choice(["none", "completed"], total_rows, p=[0.58, 0.42])

        reading_score = rng.integers(40, 100, total_rows)
        writing_score = np.clip(reading_score + rng.integers(-12, 13, total_rows), 35, 100)

        education_bonus = {
            "some high school": -2,
            "high school": 0,
            "some college": 2,
            "associate's degree": 3,
            "bachelor's degree": 4,
            "master's degree": 5,
        }

        math_score = (
            0.45 * reading_score
            + 0.42 * writing_score
            + np.where(test_preparation_course == "completed", 5, -2)
            + np.where(lunch == "standard", 2, -3)
            + np.vectorize(education_bonus.get)(parental_education)
            + np.where(gender == "male", 1, 0)
            + rng.normal(0, 4, total_rows)
        )
        math_score = np.clip(np.round(math_score), 35, 100).astype(int)

        sample_df = pd.DataFrame(
            {
                "gender": gender,
                "race_ethnicity": race_ethnicity,
                "parental_level_of_education": parental_education,
                "lunch": lunch,
                "test_preparation_course": test_preparation_course,
                "reading_score": reading_score,
                "writing_score": writing_score,
                "math_score": math_score,
            }
        )

        os.makedirs(os.path.dirname(self.ingestion_config.dataset_path), exist_ok=True)
        sample_df.to_csv(self.ingestion_config.dataset_path, index=False)
        logging.info("Sample dataset created at %s", self.ingestion_config.dataset_path)

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method")
        try:
            if not os.path.exists(self.ingestion_config.dataset_path):
                logging.info("Dataset not found. Creating a sample dataset for testing.")
                self._create_sample_dataset()

            dataframe = pd.read_csv(self.ingestion_config.dataset_path)
            logging.info("Dataset loaded with shape: %s", dataframe.shape)

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)
            dataframe.to_csv(self.ingestion_config.raw_data_path, index=False)

            train_set, test_set = train_test_split(dataframe, test_size=0.2, random_state=42)
            train_set.to_csv(self.ingestion_config.train_data_path, index=False)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False)

            logging.info("Data ingestion completed successfully")
            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path,
            )
        except Exception as error:
            raise CustomException(error, sys) from error


if __name__ == "__main__":
    ingestion = DataIngestion()
    ingestion.initiate_data_ingestion()
