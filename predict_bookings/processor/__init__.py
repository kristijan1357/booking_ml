from tools import feature_selection as fs
import pandas as pd
import processor, predictor, datetime
from joblib import load

def extract_dates(features, check_in_date, check_out_date, created_date):
    features["nights"] = fs.extract_nights(check_in_date, check_out_date)
    features["notice_period"] = fs.extract_notice_period(check_in_date, created_date)
    features["weekdays"] = fs.extract_weekdays(check_in_date, check_out_date)
    features["day_of_creation"] = fs.extract_day_of_creation(created_date)
    features["month_of_creation"] = fs.extract_month_of_creation(created_date)
    features["day_of_checkin"] = fs.extract_day_of_check_in(check_in_date)
    features["month_of_checkin"] = fs.extract_month_of_check_in(check_in_date)
    return features
    
def get_features_bookings(query_result):
    features = pd.DataFrame()
    features["book_id"] = query_result["book_id"]
    features["num_adult"] = query_result["num_adult"]
    features["num_child"] = query_result["num_child"]
    features["referer"] = query_result["referer"]

    check_in_date = pd.to_datetime(query_result["check_in_date"])
    check_out_date = pd.to_datetime(query_result["check_out_date"])
    created= pd.to_datetime(query_result["created"])
    features = extract_dates(features, check_in_date, check_out_date, created)
    
    features["room_id"] = query_result["room_id"]
    features["property_id"] = query_result["property_id"]
    
    return features

def process_records(records, areNew):
    records = pd.DataFrame(records, columns=["property_id", "book_id","check_in_date",
                                       "check_out_date", "created", 
                                       "num_adult", "num_child",
                                       "referer","room_id"])
    features = processor.get_features_bookings(records)
    predictions = predictor.predict_bookings(features.copy())

    # Prepare predictions to be inserted into db
    to_insert_predictions = pd.DataFrame()
    to_insert_predictions["book_id"] = records['book_id']
    to_insert_predictions["cancelled"] = predictions[:, 0].tolist()
    to_insert_predictions["confirmed"] = predictions[:, 1].tolist()
    d = datetime.datetime.now(datetime.timezone.utc)
    d = d.strftime("%Y-%m-%d %H:%M:%S")
    if areNew:
        to_insert_predictions["created"] = d
    to_insert_predictions["modified"] = d
    return to_insert_predictions