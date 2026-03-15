from src.pipeline.train_pipeline import TrainPipeline


if __name__ == "__main__":
    result = TrainPipeline().run_pipeline()
    print("Training completed successfully.")
    print(result)
