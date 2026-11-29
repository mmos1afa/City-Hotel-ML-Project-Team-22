def create_regression_features(df):

    df = df.copy()

    # Total number of nights
    df["TotalNights"] = (
        df["StaysInWeekendNights"]
        + df["StaysInWeekNights"]
    )

    # Total number of guests
    # remove TotalGuests from the regression dataset to avoid mesh shart ytl3 result helwa 2 adults not equal 1 adult + 1 child
    df["TotalGuests"] = (
        df["Adults"]
        + df["Children"]
        + df["Babies"]
    )

    # Identify bookings with children or babies
    df["IsFamilyBooking"] = (
        (df["Children"] + df["Babies"]) > 0
    ).astype(int)

    return df