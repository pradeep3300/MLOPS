# Student Performance Predictor MLOps Project

An end-to-end beginner-friendly MLOps project in Python that predicts student math scores using demographic and exam-related input features. The project includes modular ML pipelines, MLflow tracking, a Flask web application, Docker support, and Railway deployment files.

## Project Overview

This project predicts the target column `math_score` from the following features:

- `gender`
- `race_ethnicity`
- `parental_level_of_education`
- `lunch`
- `test_preparation_course`
- `reading_score`
- `writing_score`

The application uses supervised regression models and automatically selects the best model based on the test-set R2 score.

## Features

- Modular project structure for clean academic evaluation
- CSV-based dataset ingestion
- Automatic sample dataset generation if the dataset is missing
- Preprocessing with `ColumnTransformer`, `StandardScaler`, and `OneHotEncoder`
- Training and comparison of three regression models:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
- MLflow logging for:
  - experiment name
  - model name
  - hyperparameters
  - R2 score
  - MAE
  - RMSE
  - model artifact
- Saved model and preprocessor pickle files
- Flask web interface for interactive prediction
- Docker support for containerized execution
- Railway-ready deployment configuration

## Project Structure

```text
mlops-student-performance/
|-- app.py
|-- train.py
|-- requirements.txt
|-- Dockerfile
|-- Procfile
|-- README.md
|-- .gitignore
|-- railway.json
|-- setup.py
|-- data/
|   `-- students.csv
|-- artifacts/
|   |-- model.pkl
|   `-- preprocessor.pkl
|-- notebook/
|   `-- experimentation.ipynb
|-- src/
|   |-- __init__.py
|   |-- logger.py
|   |-- exception.py
|   |-- utils.py
|   |-- pipeline/
|   |   |-- __init__.py
|   |   |-- train_pipeline.py
|   |   `-- predict_pipeline.py
|   |-- components/
|   |   |-- __init__.py
|   |   |-- data_ingestion.py
|   |   |-- data_transformation.py
|   |   `-- model_trainer.py
|   `-- templates/
|       |-- index.html
|       `-- home.html
`-- mlruns/
```

## Machine Learning Workflow

### 1. Data Ingestion

- Reads the dataset from `data/students.csv`
- Automatically creates a sample dataset if the file is missing
- Splits data into train and test sets
- Saves intermediate CSV files in `artifacts/`

### 2. Data Transformation

- Numeric columns:
  - `reading_score`
  - `writing_score`
- Categorical columns:
  - `gender`
  - `race_ethnicity`
  - `parental_level_of_education`
  - `lunch`
  - `test_preparation_course`
- Uses a `ColumnTransformer` for preprocessing

### 3. Model Training

- Trains and evaluates multiple regression models
- Compares models using R2 score
- Saves the best model to `artifacts/model.pkl`
- Saves the fitted preprocessor to `artifacts/preprocessor.pkl`

### 4. Prediction Pipeline

- Accepts user input from the web form
- Loads saved artifacts
- Applies preprocessing and generates a predicted math score

## Local Setup

### 1. Clone or open the project

```bash
cd mlops-student-performance
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## How to Run Training

Use the dedicated root training script:

```bash
python train.py
```

This will:

- ingest data
- preprocess features
- train multiple models
- log experiments to MLflow
- save the best model and preprocessor in `artifacts/`

## How to Run MLflow UI

From the project root, run:

```bash
mlflow ui --backend-store-uri mlruns
```

Open the MLflow dashboard at:

```text
http://127.0.0.1:5000
```

If port 5000 is already being used by Flask, run MLflow on another port:

```bash
mlflow ui --backend-store-uri mlruns --port 5001
```

## How to Run the Flask App

```bash
python app.py
```

Open the application in your browser:

```text
http://127.0.0.1:5000
```

The app will automatically train the model on startup if `artifacts/model.pkl` and `artifacts/preprocessor.pkl` are missing.

## Docker Usage

### Build the Docker image

```bash
docker build -t student-performance-mlops .
```

### Run the Docker container

```bash
docker run -p 5000:5000 student-performance-mlops
```

Open:

```text
http://127.0.0.1:5000
```

## Railway Deployment

This project is ready for Railway deployment with `Dockerfile`, `Procfile`, and `railway.json`.

### Steps

1. Push the project to a GitHub repository.
2. Sign in to Railway.
3. Create a new project and choose Deploy from GitHub Repo.
4. Select the repository.
5. Railway will detect the Dockerfile and build the app.
6. Set any required environment variables if you want custom configuration.
7. Deploy the service.

The application uses:

```python
port = int(os.environ.get("PORT", 5000))
```

so it works correctly on Railway.

## GitHub Push Steps

Initialize Git and push the code:

```bash
git init
git add .
git commit -m "Initial commit for Student Performance Predictor MLOps project"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repository-name>.git
git push -u origin main
```

## Notes for Academic Evaluation

- The code is modular and follows a typical production-style ML project structure.
- Logging and exception handling are included for safer demos.
- The dataset file is included, and fallback sample-data generation is built in.
- The project can be executed locally, in Docker, and on Railway.

## Future Improvements

- Add model versioning and model registry integration in MLflow
- Add unit tests for components and pipelines
- Add CI/CD automation for GitHub Actions
- Store datasets and artifacts in cloud object storage
