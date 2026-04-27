import sys
from numpy import argmax
import pandas as pd
import numpy as np
from joblib import load, dump
import json
from catboost import CatBoostClassifier
from sklearn.metrics import confusion_matrix, accuracy_score 
import sklearn.metrics as metrics

# model performance metrics
X_test_path = sys.argv[1]
X_test_ids_path = sys.argv[2]
y_test_path = sys.argv[3]
model_path = sys.argv[4]

X_test = pd.read_csv(X_test_path, delimiter=',')
X_test_ids = pd.read_csv(X_test_ids_path, delimiter=',')
y_test = pd.read_csv(y_test_path, delimiter=',')
model = load(model_path)
combined = X_test.copy()
combined['book_id'] = X_test_ids['book_id']
combined['status'] = y_test['status']

y_pred = model.predict(X_test)
scores = {}
accuracy = accuracy_score(y_test, y_pred)
print('Validation accuracy {:.4}'.format(accuracy))
print("Confusion matrix:")
scores["accuracy"] = accuracy


conf_matrix = confusion_matrix(y_true=y_test, y_pred=model.predict(X_test))

conf_dict_temp = dict(np.ndenumerate(conf_matrix))
conf_dict = {}
conf_dict['00'] = int(conf_dict_temp[(0,0)])
conf_dict['01'] = int(conf_dict_temp[(0,1)])
conf_dict['10'] = int(conf_dict_temp[(1,0)])
conf_dict['11'] = int(conf_dict_temp[(1,1)])
scores["conf_matrix"] = conf_dict
print(scores["conf_matrix"])

predictions = model.predict_proba(X_test)
predictions_by_class = predictions[:, 1]
labels = y_test.to_numpy()

# calculating metrics for the model
precision, recall, prc_thresholds = metrics.precision_recall_curve(labels, predictions)
fpr, tpr, roc_thresholds = metrics.roc_curve(labels, predictions)

avg_prec = metrics.average_precision_score(labels, predictions)
roc_auc = metrics.roc_auc_score(labels, predictions)

fscore = (2 * precision * recall) / (precision + recall)

J = tpr - fpr
ix = argmax(J)
ix1 = argmax(fscore)
print('Optimal threshold',roc_thresholds[ix])
print('Fscore at optimal threshold',fscore[ix])
print('Maximum f-score',fscore[ix1])
print('AUC score',roc_auc)

scores["Optimal threshhold"] = roc_thresholds[ix]
scores["Fscore at optimal threshold"] = fscore[ix1]
scores["AUC score"] = roc_auc
with open("../data/output/scores.json", "w") as outfile:
    json.dump(scores, outfile)

combined['cancelled'] = predictions[:, 0].tolist()
combined['confirmed'] = predictions[:, 1].tolist()

referer_dict = load('../data/output/referrer_dict.joblib')
inv_dict = {v: k for k, v in referer_dict.items()}
combined['referer'] = combined['referer'].apply(lambda x: inv_dict[x])

dump(predictions, '../data/output/predictions.joblib')
combined.to_csv('../data/output/predictions.csv', index= False) 