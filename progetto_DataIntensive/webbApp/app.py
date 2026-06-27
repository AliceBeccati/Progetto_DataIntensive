from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR.parent / "Models"

logreg_model = joblib.load(MODELS_DIR / "logreg_model.pkl")
tree_model = joblib.load(MODELS_DIR / "tree_model.pkl")
scaler = joblib.load(MODELS_DIR / "scaler.pkl")

FEATURES = [
    "mean_ip",
    "std_ip",
    "kurtosis_ip",
    "skewness_ip",
    "mean_dm_snr",
    "std_dm_snr",
    "kurtosis_dm_snr",
    "skewness_dm_snr",
]


def class_name(prediction):
    return "Pulsar" if prediction == 1 else "Non-pulsar"


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    values = { # non-pulsar
        "mean_ip": 140.562500,
        "std_ip": 55.683782,
        "kurtosis_ip": -0.234571,
        "skewness_ip": -0.699648,
        "mean_dm_snr": 3.199833,
        "std_dm_snr": 19.110426,
        "kurtosis_dm_snr": 7.975532,
        "skewness_dm_snr": 74.242225,
    }
    # values = { # pulsar
    #     "mean_ip": 56.690608,
    #     "std_ip": 38.710598,
    #     "kurtosis_ip": 3.130655,
    #     "skewness_ip": 15.553576,
    #     "mean_dm_snr": 49.825995,
    #     "std_dm_snr": 56.468963,
    #     "kurtosis_dm_snr": 2.757069,
    #     "skewness_dm_snr": 17.931728,
    # }

    if request.method == "POST":
        for feature in FEATURES:
            values[feature] = float(request.form[feature])

        x = pd.DataFrame([[values[feature] for feature in FEATURES]],columns=FEATURES)

        x_scaled = scaler.transform(x)

        logreg_pred = logreg_model.predict(x_scaled)[0]
        tree_pred = tree_model.predict(x)[0]

        logreg_prob = logreg_model.predict_proba(x_scaled)[0][1]
        tree_prob = tree_model.predict_proba(x)[0][1]

        result = {
            "logreg_class": class_name(logreg_pred),
            "logreg_probability": round(logreg_prob * 100, 2),
            "tree_class": class_name(tree_pred),
            "tree_probability": round(tree_prob * 100, 2),
        }

    return render_template(
        "index.html",
        features=FEATURES,
        values=values,
        result=result
    )


if __name__ == "__main__":
    app.run(debug=True)