import sys
import train_model
import yaml
import pandas as pd
from joblib import dump

#params = yaml.safe_load(open('params.yaml'))['data_selection']
bookings_path = sys.argv[1]
bookings = pd.read_csv(bookings_path, delimiter=',')
bookings['created'] = pd.to_datetime(bookings['created'])
bookings['check_in_date'] = pd.to_datetime(bookings['check_in_date'])
bookings['check_out_date'] = pd.to_datetime(bookings['check_out_date'])

# select features
ds = train_model.feature_selection(bookings)

# create referrer dictionary
referer_dictionary = train_model.create_referer_dictionary(ds)
ds['referer'] = ds['referer'].apply(lambda x: referer_dictionary[x])

# add property_id
ds['property_id'] = bookings['property_id']

# save features
ds.to_csv('../data/output/features.csv', index = False)
dump(referer_dictionary, '../data/output/referrer_dict.joblib')

# save book ids
book_ids = pd.DataFrame()
book_ids["book_id"] = bookings['book_id']
book_ids.to_csv('../data/output/book_ids.csv', index = False)