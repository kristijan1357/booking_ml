from datetime import timedelta

def select_status(ds):
    # make sure the status is binary [0,1]
    def label(status):
        if status == 0:
            return 0
        if status == 1:
            return 1
        # if status == 4:
        #     return 0
        else:
            return 1

    return ds['status'].apply(lambda x: label(x))

def extract_nights(check_in_dates, check_out_dates):
    nights = (check_out_dates - check_in_dates).astype('timedelta64[D]')
    return nights.astype('int')

def extract_notice_period(check_in_dates, created_bookings_dates):
    notice_period = check_in_dates - created_bookings_dates
    return notice_period.apply(lambda x: x.days)

def extract_weekdays(check_in_dates, check_out_dates):
    weekdays = []
    for cin, cout in zip(check_in_dates, check_out_dates):
        k = 0
        while cin < cout:
            if cin.day_name() == 'Saturday' or cin.day_name() == 'Sunday':
                k += 1
            cin = cin + timedelta(days=1)
        weekdays.append(k)
    return weekdays

def extract_day_of_creation(created_bookings_dates):
    return created_bookings_dates.apply(lambda x: x.day)

def extract_month_of_creation(created_bookings_dates):
    return created_bookings_dates.apply(lambda x: x.month)

def extract_day_of_check_in(check_in_dates):
    return check_in_dates.apply(lambda x: x.day)

def extract_month_of_check_in(check_in_dates):
    return check_in_dates.apply(lambda x: x.month)
