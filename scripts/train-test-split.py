import sys
import pandas as pd
import train_model
import yaml

features_path = sys.argv[1]
book_ids_path = sys.argv[2]

features = pd.read_csv(features_path, delimiter=',')
book_ids = pd.read_csv(book_ids_path, delimiter=',')
properties = features.property_id.unique()

# adding book_ids to features
features["book_id"] = book_ids["book_id"]

# split dataset into training set and test set
params = yaml.safe_load(open('params.yaml'))['train-test-split']
test_size = float(params['test-size'])
random_state = int(params['random_state'])

X, y, X_train, X_test, y_train, y_test = None, None, None, None, None, None
for prop in properties:
    prop_features = features[features["property_id"] == prop]
    if len(prop_features) < 50:
        print(f'{prop} : {len(prop_features)}')
        continue
    # split dataset in features and target variable
    X_prop, y_prop = train_model.features_target_split(prop_features)
    X_train_prop, X_test_prop, y_train_prop, y_test_prop = train_model.train_test_split(X_prop, y_prop, test_size=test_size, random_state=1) # 80% training and 20% test
    if X_train is None:
        X_train, X_test, y_train, y_test = X_train_prop, X_test_prop, y_train_prop, y_test_prop
    else:
        X_train = X_train.append(X_train_prop, ignore_index=True)
        X_test = X_test.append(X_test_prop, ignore_index=True)
        y_train = y_train.append(y_train_prop, ignore_index=True)
        y_test = y_test.append(y_test_prop, ignore_index=True)

# Save book ids for X splits
X_train["book_id"].to_csv('../data/output/X_train_ids.csv', header='book_id', index=False)
X_test["book_id"].to_csv('../data/output/X_test_ids.csv', header='book_id', index=False)

# Save train and test data
X_train = X_train.drop(['book_id'], axis=1)
X_train.to_csv('../data/output/X_train.csv', index=False)
y_train.to_frame().to_csv('../data/output/y_train.csv', index=False)

X_test = X_test.drop(['book_id'], axis=1)
X_test.to_csv('../data/output/X_test.csv', index=False)
y_test.to_frame().to_csv('../data/output/y_test.csv', index=False)