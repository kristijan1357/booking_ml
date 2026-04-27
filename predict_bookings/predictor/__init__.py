import pandas as pd
import DeployedModel
from joblib import load
from catboost import CatBoostClassifier
from os import environ

def load_model():
    model_path = environ.get('MODEL_PATH', '/tmp/packaged_model.joblib')
    model = load(model_path)
    return model

def predict_bookings(to_predict):
    property_bookings = False
    result = pd.DataFrame(columns=["book_id", "predictions"])

    result["book_id"] = to_predict["book_id"]
    to_predict.drop(['book_id'], axis='columns', inplace=True)
    model = load_model()
    predictions = model.predict(to_predict)
    return predictions