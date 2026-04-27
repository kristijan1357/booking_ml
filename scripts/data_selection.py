import sys
import train_model
import yaml

params = yaml.safe_load(open('params.yaml'))['data_selection']

property_id = params['property_id']
if property_id:
    property_id = int(property_id)
created_from = params['created_from']
created_to = params['created_to']
check_in_to = params['check_in_to']

bookings_path = sys.argv[1]

bookings = train_model.load_bookings(created_from, created_to, check_in_to, property_id, bookings_path)
bookings.to_csv('../data/output/bookings.csv', index= False)