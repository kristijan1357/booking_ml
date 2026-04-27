TMP_TABLE = 'ml_model.modified_predictions'

def get_bookings_qstring(table):
    return f"""
    select b.property_id, b.book_id, b.check_in_date,
       b.check_out_date, b.created, 
       b.num_adult, b.num_child, b.referer,
       b.room_id
       from bi.ml_model.booking b left join {table} np on b.book_id = np.book_id
       where np.book_id is null;
    """

def get_modified_bookings_qstring(table):
   return f"""
    select b.property_id, b.book_id, b.check_in_date,
       b.check_out_date, b.created, 
       b.num_adult, b.num_child, b.referer,
       b.room_id
       from bi.ml_model.booking b left join {table} np on b.book_id = np.book_id
       where np.modified < b.modified;
    """