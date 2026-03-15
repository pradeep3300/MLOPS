import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.exception import CustomException
from src.logger import logging


class TrainPipeline:
    def run_pipeline(self):
        try:
            logging.info("Training pipeline started")

            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion()

            transformation = DataTransformation()
            train_arr, test_arr, _ = transformation.initiate_data_transformation(train_path, test_path)

            trainer = ModelTrainer()
            training_result = trainer.initiate_model_trainer(train_arr, test_arr)

            logging.info("Training pipeline completed")
            return training_result
        except Exception as error:
            raise CustomException(error, sys) from error


if __name__ == "__main__":
    result = TrainPipeline().run_pipeline()
    print("Training complete")
    print(result)
