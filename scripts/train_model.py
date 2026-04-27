#!/usr/bin/env python
# coding: utf-8
# release: 0.3

# importing libraries
import argparse
import os as os
from os import path
import logging

import numpy as np
import pandas as pd
import json
import feature_selection as fs
from joblib import dump
from datetime import datetime, timezone

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score
import shap

def parse_arguments():
    # parse arguments
    parser = argparse.ArgumentParser()

    # arguments
    parser.add_argument('--property_id', type=int, default=66252, help='the id of the property')
    parser.add_argument('--created_from', type=str, default='2018-01-01', help='the earliest date the bookings were created')
    parser.add_argument('--created_to', type=str, default='2019-12-31', help='the latest date the bookings were created')
    parser.add_argument('--check_in_to', type=str, default='2020-03-01', help='the latest check in date of the bookings')

    parser.add_argument('--bookings_path', type=str, default=None, help='location path to the bookings dataset')

    parser.add_argument('--test_size', type=float, default=0.2, help='percentage size of test set')
    parser.add_argument('--ignore_features', type=str, nargs='+', help='features to be ignored in training process')
    parser.add_argument('--early_stopping_rounds', type=int, help='stops the training after the specified number of iterations since the iteration with the optimal metric value')

    parser.add_argument('--iterations', type=int, default=2000, help='number of model training iterations')
    parser.add_argument('--learning_rate', type=float, default=0.1, help='learning rate of the')
    parser.add_argument('--verbose', type=int, default=100, help='logging period of training iteration')
    parser.add_argument('--dont-save', dest='save_model', action='store_false', help='option not to save the model')
    parser.set_defaults(save_model=True)
    parser.add_argument('--feature-importance', dest='feature_importance', action='store_true', help='option show feature importance')
    parser.set_defaults(feature_importance=False)

    args = parser.parse_args()
    print(args)
    return args

# ---------- main functions ----------

def load_bookings(created_from, created_to, check_in_to, property_id, bookings_path):
    bookings = pd.read_csv(bookings_path, delimiter=',')
    if property_id:
        bookings = bookings[bookings['property_id'] == property_id]
    bookings['created'] = pd.to_datetime(bookings['created'])
    bookings['check_in_date'] = pd.to_datetime(bookings['check_in_date'])
    bookings['check_out_date'] = pd.to_datetime(bookings['check_out_date'])
    bookings = bookings[(bookings['created'] >= np.datetime64(created_from)) &
                        (bookings['created'] <= np.datetime64(created_to)) &
                        (bookings['check_in_date'] < np.datetime64(check_in_to))]
    return bookings

def feature_selection(bookings):
    ds = bookings[
        ['status', 'num_adult', 'num_child', 'referer', 'currency', 'price', 'room_id', 'rooms_booked']].copy()

    check_in_dates = bookings['check_in_date']
    check_out_dates = bookings['check_out_date']
    created_bookings_dates = bookings['created']

    # select bookings status
    ds['status'] = fs.select_status(ds)

    # extract nights spent and notice period
    ds['nights'] = fs.extract_nights(check_in_dates, check_out_dates)
    ds['notice_period'] = fs.extract_notice_period(check_in_dates, created_bookings_dates)

    # extracting weekdays
    ds['weekdays'] = fs.extract_weekdays(check_in_dates, check_out_dates)

    # Extracting days and months from the features with dates
    ds['day_of_creation'] = fs.extract_day_of_creation(created_bookings_dates)
    ds['month_of_creation'] = fs.extract_month_of_creation(created_bookings_dates)
    ds['day_of_checkin'] = fs.extract_day_of_check_in(check_in_dates)
    ds['month_of_checkin'] = fs.extract_month_of_check_in(check_in_dates)
    return ds

def create_referer_dictionary(ds):
    # transform categorical variables
    referers = ds.referer.unique()
    referer_dictionary = {}
    value = 1
    for referer in referers:
        referer_dictionary[referer] = value
        value += 1
    return referer_dictionary

def save_referrer_dictionary(referrer_dictionary, property_id, model_id):
    model_id_path = definitions.get_model_id_path(property_id, model_id)
    if not path.exists(model_id_path):
        try:
            definitions.get_model_id_path(property_id, model_id)
            os.makedirs(model_id_path)
        except OSError:
            print("Creation of the directory %s failed" % path)

    referrers_path = definitions.get_referrers_path(property_id, model_id)
    try:
        dump(referrer_dictionary, referrers_path)
        return True
    except:
        print("Failed to save the referrer dictionary!")
        return False

# booking descriptive statistics
def get_stats(bookings):
    size = len(bookings)
    cancelled = len(bookings[bookings['status'] == 0])
    completed = len(bookings[bookings['status'] >= 1])
    return size,  cancelled, completed

# split data into target variable y and features X
def features_target_split(ds):
    feature_cols = ['num_adult', 'num_child', 'referer', 'nights', 'notice_period', 'weekdays', 'day_of_creation',
                    'month_of_creation', 'day_of_checkin', 'month_of_checkin', 'room_id', 'property_id', 'book_id']

    X = ds[feature_cols]  # Features
    y = ds.status  # Target variable
    return X, y

# save data for training and testing
def save_train_test_data(X_train, X_test, y_train, y_test, property_id, model_id):
    train_path = definitions.get_data_train_path(property_id, model_id)
    print('Train path is {0}',train_path)
    if not path.exists(train_path):
        os.makedirs(train_path)
    X_train.to_csv(definitions.get_xtrain_data_path(property_id, model_id), index=False)
    y_train.to_frame().to_csv(definitions.get_ytrain_data_path(property_id, model_id), index=False)

    test_path = definitions.get_data_test_path(property_id, model_id)
    if not path.exists(test_path):
        os.makedirs(test_path)
    X_test.to_csv(definitions.get_xtest_data_path(property_id, model_id), index=False)
    y_test.to_frame().to_csv(definitions.get_ytest_data_path(property_id, model_id), index=False)
    return True

# draw feature importance
def show_feature_importance(model, X_test, y_test, cat_features):
    shap_values = model.get_feature_importance(Pool(X_test, label=y_test,cat_features=cat_features),
                                                                     type="ShapValues")
        
    shap_values = shap_values[:,:-1]
    shap.summary_plot(shap_values, X_test, plot_type="bar")
        
    # feature importance shap summary
    shap.initjs()
    shap.summary_plot(shap_values, X_test)
    return

# ---------- helper functions ----------

def get_model_id(info):
    if not path.exists(info):
        return 0
    with open(info) as json_file:
        data = json.load(json_file) 
    return data['next_id']

def increment_model_id(property_id, model_id):
    data = {'next_id':model_id + 1}
    info_path = definitions.get_info_json_path(property_id)
    with open(info_path, "w") as outfile:
        json.dump(data, outfile)
    return

def create_info(property_id):
    data = {'next_id':0}
    info_path = definitions.get_info_json_path(property_id)
    with open(info_path, "w") as outfile:
        json.dump(data, outfile)
    return

def save_model_json(model, property_id, model_id, pool):
    model.save_model(
        definitions.get_model_json_path(property_id, model_id),
        format = "json",
        pool = pool
    )
    return

def save_model(property_id, model):
    info_path = definitions.get_info_json_path(property_id)
    if not path.exists(info_path):
        create_info(property_id)
    
    model_id = get_model_id(info_path)
    dump(model, definitions.get_model_path(property_id, model_id))
    return

def make_models_property_dir(property_id):
    path = definitions.get_model_properties_path(property_id)
    try:
        os.makedirs(path)
        return True
    except OSError:
        print("Creation of the directory %s failed" % path)
        return False

def log_model(log):
    log_df = pd.DataFrame(log, index = [0])
    log_path = definitions.get_model_log_path()
    if not path.exists(log_path):
        log_df.to_csv(log_path, index = False)
    else:
        with open(log_path, "a") as logfile:
            logfile.write(log_df.to_csv(index=False, header=False))
    return True

def input_arguments_to_dict(opt):
    input_arguments = vars(opt)
    return input_arguments

def features_to_dict(X, ignore_features):
    features_dict = {}
    for name in X.columns:
        features_dict[name] = True
    if ignore_features:
        for feature in ignore_features:
            features_dict[feature] = False
    return features_dict

def stats_to_dict(size, cancelled, completed, cancelled_proba_stats):
    stats_dict = {}
    stats_dict['size'] = size
    stats_dict['cancelled'] = cancelled
    stats_dict['completed'] = completed
    stats_dict['cancelled_probabilities'] = cancelled_proba_stats
    return stats_dict

def performance_to_dict(validation_accuracy, conf_matrix):
    performance = {}
    performance['validation_accuracy'] = validation_accuracy
    performance['confusion_matrix'] = conf_matrix
    return performance

def cancelled_proba_stats(predictions):
    cancelled_proba_predictions = {"0-10":0,"10-20":0,
                                   "20-30":0,"30-40":0,
                                   "40-50":0, "50-60":0, 
                                   "60-70":0, "70-80":0, 
                                   "80-90":0, "90-100":0}
    cancelled = predictions[:,0]
    for c in cancelled:
        if c >= 0.0 and c < 0.1:
            cancelled_proba_predictions["0-10"] += 1
        elif c >= 0.1 and c < 0.2:
            cancelled_proba_predictions["10-20"] += 1
        elif c >= 0.2 and c < 0.3:
            cancelled_proba_predictions["20-30"] += 1
        elif c >= 0.3 and c < 0.4:
            cancelled_proba_predictions["30-40"] += 1
        elif c >= 0.4 and c < 0.5:
            cancelled_proba_predictions["40-50"] += 1
        elif c >=0.5 and c < 0.6:
            cancelled_proba_predictions["50-60"] += 1
        elif c >=0.6 and c < 0.7:
            cancelled_proba_predictions["60-70"] += 1
        elif c >= 0.7 and c < 0.8:
            cancelled_proba_predictions["70-80"] += 1
        elif c >= 0.8 and c < 0.9:
            cancelled_proba_predictions["80-90"] += 1
        elif c>= 0.9:
            cancelled_proba_predictions["90-100"] += 1
    return cancelled_proba_predictions

def setup_bookings_path(property_id):
    bookings_path = definitions.get_bookings_path(property_id)
    return bookings_path

def setup_error_logging():
    LOG_FILENAME = definitions.get_error_log_path()
    logging.basicConfig(filename=LOG_FILENAME, level=logging.DEBUG)
    return

def add_to_dvc(file_path):
    try:
        os.system(f'dvc add {file_path}')
        os.system(f'git add -f {file_path}.dvc')
        return True
    except:
        return False

# ---------- main function ----------

def main(args):
    # declaring parsed arguments
    property_id = args.property_id
    created_from = args.created_from
    created_to = args.created_to
    check_in_to = args.check_in_to
    bookings_path = args.bookings_path
    iterations = args.iterations
    learning_rate = args.learning_rate
    save_model_flag = args.save_model
    feature_importance = args.feature_importance
    verbose = args.verbose
    test_size = args.test_size
    ignore_features = args.ignore_features
    early_stopping_rounds = args.early_stopping_rounds

    # setup directories and variable requirements to save the model
    if not bookings_path:
        bookings_path = setup_bookings_path(property_id)

    if save_model_flag:
        # if the property has no prior models, make the models directory for that property
        model_property_path = definitions.get_model_properties_path(property_id)
        if not path.exists(model_property_path):
            make_models_property_dir(property_id)
        
        # get the model_id for the model to be trained
        info_path = definitions.get_info_json_path(property_id)
        if not path.exists(info_path):
            create_info(property_id)
        model_id = get_model_id(info_path)
        # declare a log directory
        log = {}
    
    # load bookings
    bookings = load_bookings(created_from, created_to, check_in_to, property_id, bookings_path)

    # booking descriptive statistics
    size, cancelled, completed = get_stats(bookings)

    print('size:', size)
    print('cancelled:',cancelled, cancelled/size)
    print('completed:',completed, completed/size)

    # select features
    ds = feature_selection(bookings)

    # create referrer dictionary
    referer_dictionary = create_referer_dictionary(ds)
    ds['referer'] = ds['referer'].apply(lambda x: referer_dictionary[x])

    # save referrer dictionary
    if save_model_flag:
        save_referrer_dictionary(referer_dictionary, property_id, model_id)

    # split dataset in features and target variable
    X, y = features_target_split(ds)

    # split dataset into training set and test set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=1) # 80% training and 20% test

    # Save train and test data
    if save_model_flag:
        save_train_test_data(X_train, X_test, y_train, y_test, property_id, model_id)
        add_to_dvc(definitions.get_xtrain_data_path(property_id, model_id))
        add_to_dvc(definitions.get_ytrain_data_path(property_id, model_id))
        add_to_dvc(definitions.get_xtest_data_path(property_id, model_id))
        add_to_dvc(definitions.get_ytest_data_path(property_id, model_id))

    # set training parameters
    if save_model_flag:
        train_dir = f'{definitions.get_model_id_path(property_id, model_id)}/catboost_info'
    else:
        train_dir = None
        
    params = {
        'iterations':iterations,
        'learning_rate': learning_rate,
        'verbose': verbose,
        'allow_writing_files': save_model_flag,
        'train_dir': train_dir
    }
    
    # optional parametar settings
    if ignore_features:
        params['ignored_features'] = ignore_features
    if early_stopping_rounds:
        params['early_stopping_rounds'] = early_stopping_rounds

    # indexes for categorical features
    cat_features = [2,6,7,8,9,10]

    # make a training and validation pool
    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    validate_pool = Pool(X_test, y_test, cat_features=cat_features)

    # start training model
    model = CatBoostClassifier(**params)
    model.fit(train_pool, eval_set=validate_pool)

    # save model
    if save_model_flag:
        save_model(property_id, model)
        save_model_json(model, property_id, model_id, train_pool)
        increment_model_id(property_id, model_id)
        add_to_dvc(definitions.get_model_id_path(property_id, model_id))

    # model performance metrics
    accuracy = accuracy_score(y_test, model.predict(X_test))
    print('Validation accuracy {:.4}'.format(accuracy))
    print("Confusion matrix:")
    conf_matrix = confusion_matrix(y_true=y_test, y_pred=model.predict(X_test))
    print(conf_matrix)
    predictions = model.predict_proba(X_test)
    
    # log model
    if save_model_flag:
        log['model_name'] = f'model_CB_{property_id}-{model_id}'
        log['property_id'] = property_id
        log['model_id'] = model_id
        log['settings'] = json.dumps(input_arguments_to_dict(args))
        log['features'] = json.dumps(features_to_dict(X, ignore_features))
        log['desc_stats'] = json.dumps(stats_to_dict(size, cancelled, completed,
                                       cancelled_proba_stats(predictions)))
        log['performance'] = json.dumps(performance_to_dict(accuracy, conf_matrix.tolist()))
        log['status'] = 0
        log['description'] = None
        log['datetime_created'] = datetime.today()
        log_model(log)

    # feature importance histogram
    if feature_importance:
        show_feature_importance(model, X_test, y_test, cat_features)

if __name__ == '__main__':
    try:
        setup_error_logging()
        args = parse_arguments()
        main(args)
    except:
        logging.exception(f'Datetime:{datetime.now().astimezone(timezone.utc)}')
        raise
    pass