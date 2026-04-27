import pandas as pd
import psycopg2
import os
from tools import definitions
from io import StringIO

def get_bookings(settings, type, table):
    query_result = get_db_bookings(settings, type, table)
    # validator.query_is_empty(query_result, book_ids)
    query_result = pd.DataFrame(query_result, columns=["property_id", "book_id","check_in_date",
                                       "check_out_date", "created", 
                                       "num_adult", "num_child",
                                       "referer","room_id"])
    return query_result

def get_conn(settings):
    # Create a database connection
    conn = psycopg2.connect(
    database=settings.DB_NAME,
    user=settings.DB_USER,
    host=settings.DB_HOST,
    port=settings.DB_PORT,
    password=settings.DB_PASSWORD
    )
    return conn


def connect_db(settings):
    # Create a database connection
    print('Connecting to database ...')
    conn = psycopg2.connect(
    database=settings.DB_NAME,
    user=settings.DB_USER,
    host=settings.DB_HOST,
    port=settings.DB_PORT,
    password=settings.DB_PASSWORD,
    connect_timeout=10
    )

    # Get a database cursor
    cur = conn.cursor()
    print('Connection established')
    return cur


def query_bookings(cur, table):
    cur.execute(f"""
    select b.property_id, b.book_id, b.check_in_date,
       b.check_out_date, b.created, 
       b.num_adult, b.num_child, b.referer,
       b.room_id
       from ml_model.booking b left join {table} np on b.book_id = np.book_id
       where np.book_id is null;
    """)
    # Get the result
    result = cur.fetchall()
    return result


def query_modified_bookings(cur, table):
    cur.execute(f"""
    select b.property_id, b.book_id, b.check_in_date,
       b.check_out_date, b.created, 
       b.num_adult, b.num_child, b.referer,
       b.room_id
       from ml_model.booking b left join {table} np on b.book_id = np.book_id
       where np.modified < b.modified;
    """)
    # Get the result
    result = cur.fetchall()
    return result


def query_update_modified_bookings(settings, table, tmp_table):
    conn = get_conn(settings)
    cur = conn.cursor()
    try:
        cur.execute(f"""
        UPDATE {table} as np
        SET cancelled = mp.cancelled, confirmed = mp.confirmed, modified = mp.modified
        FROM {tmp_table} mp 
        WHERE np.book_id = mp.book_id
        """)
        cur.execute(f"""
        delete from {tmp_table};
        """)
        conn.commit()
    except (Exception, psycopg2.DatabaseError) as error:
        print("Error: %s" % error)
        conn.rollback()
        cur.close()
        raise
    print(f"query_update_modified_bookings() finished updating {table} with the modified bookings")
    cur.close()
    return True


def get_db_bookings(settings, type, table):
    cur = connect_db(settings)
    if type == 0:
        result = query_bookings(cur, table)
        cur.close()
    else:
        result = query_modified_bookings(cur, table)
        cur.close()
    return result


def copy_from_file(conn, df, table):
    """
    Here we are going save the dataframe on disk as 
    a csv file, load the csv file  
    and use copy_from() to copy it to the table
    """
    # Save the dataframe to disk
    # tmp_df = "./tmp_dataframe.csv"
    # df.to_csv(tmp_df, index=False, header=False)
    # f = open(tmp_df, 'r')

    buffer = StringIO()
    df.to_csv(buffer, index=False, header=False)
    buffer.seek(0)

    cursor = conn.cursor()
    try:
        # cursor.copy_from(f, table, sep=",")
        cursor.copy_from(buffer, table, sep=",")
        conn.commit()
    except (Exception, psycopg2.DatabaseError) as error:
        #os.remove(tmp_df)
        print("Error: %s" % error)
        conn.rollback()
        cursor.close()
        raise
    print("copy_from_file() done")
    cursor.close()
    #os.remove(tmp_df)
    return True


def push_predictions(settings, df, table):
    conn = get_conn(settings)
    copy_from_file(conn, df, table)
    return True

def fetch_large_bookings(settings, table, areNew):
    conn = get_conn(settings)
    cursor = conn.cursor(name='fetch_large_results')
    if areNew:
        query = definitions.get_bookings_qstring(table)
    else:
        query = definitions.get_modified_bookings_qstring(table)
    try:
        cursor.execute(query)
    except (Exception, psycopg2.DatabaseError) as error:
        print("Error: %s" % error)
        conn.rollback()
        cursor.close()
        raise
    return cursor, conn