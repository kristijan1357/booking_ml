import numpy as np

class DeployedModel:
    def __init__(self, models: list, artefacts: list):
        self.models = models
        self.artefacts = artefacts

    def predict(self, to_predict):
        to_predict = map_referrers(self.artefacts[0], to_predict)
        to_predict = map_property_id(self.artefacts[1], to_predict)
        return self.models[0].predict_proba(to_predict)


def map_referrers(referer_dict, to_predict):
        to_predict['referer'] = to_predict['referer'].apply(lambda x: referer_dict[x] if x in referer_dict.keys() else '')
        return to_predict

def map_property_id(property_id_list, to_predict):
    to_predict['property_id'] = to_predict['property_id'].apply(lambda x: x if x in property_id_list else '')
    return to_predict