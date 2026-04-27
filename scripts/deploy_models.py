import definitions as df
import pandas as pd
import json
import os
import DeployedModel as dm
from joblib import dump, load
from catboost import CatBoostClassifier
import s3

# ----- helper functions -----
def get_best_model_log(log, property_id):
    property_logs = log[log["property_id"] == property_id]

    property_logs["performance"] = property_logs["performance"].apply(lambda x: json.loads(x))
    property_logs["performance"] = property_logs["performance"].apply(lambda x: x["validation_accuracy"])

    best_model_log = property_logs[property_logs["performance"] == property_logs["performance"].max()].copy()
    return best_model_log

def get_best_model(best_model_log):
    best_model_property_id = best_model_log["property_id"].iloc[0]
    best_model_id = best_model_log["model_id"].iloc[0]

    model_path = df.get_model_path(best_model_property_id, best_model_id)
    referer_path = df.get_referrers_path(best_model_property_id, best_model_id)

    best_model = load(model_path)
    referer = load(referer_path)
    return best_model, referer, best_model_property_id, best_model_id

def package_model(to_deploy, best_model, property_id, referer):
    packaged_model = dm.DeployedModel([best_model],[referer])
    deployed_models_path = df.get_deployed_models_path()
    if not os.path.exists(deployed_models_path):
         os.makedirs(deployed_models_path)
    packaged_model_path = df.get_deployed_model_path(property_id)
    dump(packaged_model, packaged_model_path)
    packaged_model_name = f'packaged_model_{property_id}.joblib'
    to_deploy[packaged_model_name] = packaged_model_path
    return True

def update_model_status(property_ids, model_ids):
    models_log_path = df.get_model_log_path()
    log = pd.read_csv(models_log_path)
    pd.options.mode.chained_assignment = None
    for prop_id, mod_id in zip(property_ids, model_ids):
        log["status"][(log["property_id"] == prop_id) & (log["model_id"] == mod_id)] = 1
    log.to_csv(models_log_path, index = False)
    return True

# ----- deploy functions ----
def deploy_all():
    models_log_path = df.get_model_log_path()
    log = pd.read_csv(models_log_path)
    properties = log["property_id"].unique()
    to_deploy = {}
    best_models_property_ids = []
    best_models_ids = []

    for prop in properties:
        best_model_log = get_best_model_log(log, prop)
        best_model, referer, best_model_property_id, best_model_id = get_best_model(best_model_log)
        best_models_property_ids.append(best_model_property_id)
        best_models_ids.append(best_model_id)
        package_model(to_deploy, best_model, prop, referer)

    return to_deploy, best_models_property_ids, best_models_ids

def push_deployed_models(to_deploy):
    s3.upload_models(to_deploy)
    return True

to_deploy, properties, model_ids = deploy_all()
deployed = push_deployed_models(to_deploy)
if deployed:
    status_changed = update_model_status(properties, model_ids)
    if status_changed:
        print("The models have been successfully deployed!")