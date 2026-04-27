import yaml
import sys
import pandas as pd
from joblib import dump
from catboost import CatBoostClassifier, Pool

params = yaml.safe_load(open('params.yaml'))['train']

iterations = int(params['iterations'])
learning_rate = float(params['learning_rate'])
verbose = int(params['verbose'])
train_dir = params['train_dir']

ignore_features = params['ignore_features']
early_stopping_rounds = params['early_stopping_rounds']
save_model_flag = params['allow_writing_files']

# set training parameters
params = {
    'iterations':iterations,
    'learning_rate': learning_rate,
    'verbose': verbose,
    'allow_writing_files': save_model_flag,
    'train_dir': train_dir
    }
    
# optional parametar settings
if ignore_features:
    params['ignored_features'] = list(ignore_features)
if early_stopping_rounds:
    params['early_stopping_rounds'] = int(early_stopping_rounds)

# indexes for categorical features
cat_features = [2,6,7,8,9,10,11]

# make a training and validation pool
X_train_path = sys.argv[1]
y_train_path = sys.argv[2]
X_test_path = sys.argv[3]
y_test_path = sys.argv[4]

X_train = pd.read_csv(X_train_path, delimiter=',')
y_train = pd.read_csv(y_train_path, delimiter=',')
X_test = pd.read_csv(X_test_path, delimiter=',')
y_test = pd.read_csv(y_test_path, delimiter=',')

train_pool = Pool(X_train, y_train, cat_features=cat_features)
validate_pool = Pool(X_test, y_test, cat_features=cat_features)

# start training model
model = CatBoostClassifier(**params)
model.fit(train_pool, eval_set=validate_pool)

# save model
dump(model, '../data/output/trained_model.joblib')