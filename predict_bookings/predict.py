import os
import json
import sys
import pandas as pd
from db import db_communicator
import settings as st
import processor
import predictor
import DeployedModel
import datetime
import psycopg2
from tools import model_s3, definitions
from os import path
from os import environ

def predict_bookings(settings,table,batch_size,areNew):
    # Get bookings
    cursor, conn = db_communicator.fetch_large_bookings(settings, table, areNew)
    count = 0

    while True:
        try:
            records = cursor.fetchmany(size=batch_size)
        except (Exception, psycopg2.DatabaseError) as error:
            print("Error: %s" % error)
            cursor.close()
            raise
        if not records:
            if count == 0:
                print("No new bookings to predict")
            break

        to_insert_predictions = processor.process_records(records, areNew)

        if areNew:   
            # insert the predictions into db
            if db_communicator.push_predictions(settings, to_insert_predictions, table):
                count = count + len(to_insert_predictions)
            print(f'Finished inserting a total of {count} new bookings into {table}')
        else:
            # Insert the modified predictions into bi.ml_model.modified_predictions
            tmp_table = definitions.TMP_TABLE
            if db_communicator.push_predictions(settings, to_insert_predictions, tmp_table):
                count = count + len(to_insert_predictions)
            # Update modified predictions in table from bi.ml_model.modified_predictions
            db_communicator.query_update_modified_bookings(settings, table, tmp_table)
            print(f'Finished updating a total of {count} modified bookings into {table}')
    cursor.close()
    conn.close()


def predict():
    # Read env variables
    creds = os.environ['creds']
    config = os.environ['config']
    table = os.environ['table']
    batch_size = int(os.environ['batch_size'])

    tmp_table = 'bi.ml_model.modified_predictions'

    print('predict.py started with env variables:')
    print(f'creds = {creds}')
    print(f'config = {config}')
    print(f'table = {table}')

    # Setup config depending on enviroment
    if config == 'dev':
        settings = st.DevConfig()
    elif config == 'prod':
        settings = st.ProdConfig()
    elif config == 'mac':
        settings = st.MacConfig()
    elif config == 'env':
        settings = st.EnvConfig()
    else:
        settings = st.Config()

    print(f'Settings loaded from {config}:')
    print(f'  DB_HOST:{settings.DB_HOST}')
    print(f'  DB_PORT:{settings.DB_PORT}')
    print(f'  DB_NAME:{settings.DB_NAME}')
    print(f'  DB_USER:{settings.DB_USER}')
    print(f'  DB_PASSWORD:{"*"*len(settings.DB_PASSWORD)}')

    # Pull the deployed ml model

    if environ.get('MODEL_PATH', '') == '':
        model_s3.pull_model()
    else:
        print('Using mounted model from /tmp/packaged_model.joblib')

    # Get new bookings
    predict_bookings(settings,table,batch_size,True)

    # Get modified bookings
    predict_bookings(settings,table,batch_size,False)

    print('predict.py finished running')


def handler(event, context):
    predict()
    body = {
        "message": "Function invocation succeeded ",
        "input": event
    }
    response = {
        "statusCode": 200,
        "body": json.dumps(body)
    }
    return response
