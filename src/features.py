def add_hour(X):
    # Time is seconds since the first transaction, so turn it into hour of the day
    X = X.copy()
    X["Hour"] = (X["Time"] % 86400) // 3600
    return X.drop(columns="Time")
