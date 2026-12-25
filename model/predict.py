"""Load the trusted, locally trained artifacts and predict in INR."""
from pathlib import Path

import joblib
import numpy as np

from .preprocess import prepare_input

MODEL_DIR = Path(__file__).resolve().parent


def load_artifacts():
    return (
        joblib.load(MODEL_DIR / "car_price_pipeline.pkl"),
        joblib.load(MODEL_DIR / "metadata.pkl"),
    )


def inference(data, artifacts=None):
    pipeline, metadata = artifacts if artifacts is not None else load_artifacts()
    features = prepare_input(data, metadata)
    log_price = float(pipeline.predict(features)[0])
    return max(0.0, float(np.expm1(log_price)))
