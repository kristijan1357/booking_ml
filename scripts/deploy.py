import pandas as pd
import DeployedModel as dm
from joblib import dump, load
from catboost import CatBoostClassifier
import s3

def package_model():
    model = load('trained_model.joblib')
    referrer_dict = load('referrer_dict.joblib')
    
    property_ids = pd.read_csv('features.csv', delimiter=',')
    property_ids = list(property_ids['property_id'].unique())
    
    deployed_model = dm.DeployedModel([model], [referrer_dict, property_ids])
    
    dump(deployed_model, 'packaged_model.joblib')
    return True

if package_model():
    if s3.upload_model():
        print("The model has been deployed.")