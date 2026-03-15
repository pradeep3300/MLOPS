import os

from flask import Flask, render_template, request

from src.logger import logging
from src.pipeline.predict_pipeline import CustomData, PredictPipeline
from src.pipeline.train_pipeline import TrainPipeline


BASE_DIR = os.path.abspath(os.path.dirname(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "src", "templates")
MODEL_PATH = os.path.join(BASE_DIR, "artifacts", "model.pkl")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "artifacts", "preprocessor.pkl")


app = Flask(__name__, template_folder=TEMPLATE_DIR)


def ensure_artifacts() -> None:
    if os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH):
        return

    logging.info("Model artifacts not found. Running training pipeline automatically.")
    TrainPipeline().run_pipeline()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predictdata", methods=["GET", "POST"])
def predict_datapoint():
    if request.method == "GET":
        return render_template("home.html")

    try:
        ensure_artifacts()

        data = CustomData(
            gender=request.form.get("gender", "female"),
            race_ethnicity=request.form.get("race_ethnicity", "group C"),
            parental_level_of_education=request.form.get(
                "parental_level_of_education", "some college"
            ),
            lunch=request.form.get("lunch", "standard"),
            test_preparation_course=request.form.get("test_preparation_course", "none"),
            reading_score=float(request.form.get("reading_score", 0)),
            writing_score=float(request.form.get("writing_score", 0)),
        )

        prediction_pipeline = PredictPipeline()
        prediction = prediction_pipeline.predict(data.get_data_as_data_frame())[0]

        return render_template(
            "home.html",
            results=f"Predicted Math Score: {prediction:.2f}",
        )
    except Exception as error:
        logging.exception("Prediction request failed")
        return render_template("home.html", error_message=str(error))


if __name__ == "__main__":
    ensure_artifacts()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
