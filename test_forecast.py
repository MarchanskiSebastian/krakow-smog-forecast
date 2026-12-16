import numpy as np
import pandas as pd

from forecast import HORIZON, WEATHER, features


def frame(hours=200):
    index = pd.date_range("2026-12-01", periods=hours, freq="h")
    df = pd.DataFrame({"pm25": np.arange(hours, dtype=float), "wind_direction_10m": 90.0}, index=index)
    for col in WEATHER:
        df[col] = 1.0
    return df


def test_target_is_pm25_horizon_hours_later():
    x = features(frame())
    assert (x["y"] - x["pm25_lag0"] == HORIZON).all()
    assert (x["pm25_lag0"] - x["pm25_lag12"] == 12).all()
    assert (x["hour"] == (x.index + pd.Timedelta(hours=HORIZON)).hour).all()


def test_missing_hour_drops_rows_instead_of_shifting():
    df = frame()
    df.loc[df.index[100], "pm25"] = np.nan
    x = features(df)
    # Rows whose lags or target touch the missing hour are dropped, the rest keep exact offsets.
    assert (x["y"] - x["pm25_lag0"] == HORIZON).all()
    assert len(x) < len(features(frame()))


def test_daily_predicts_each_horizon_from_last_pm25_hour_and_scores_later():
    from daily import predict, update

    df = frame(300)
    df.loc[df.index[-3:], "pm25"] = np.nan  # weather is newer than the last PM2.5 reading
    future = frame(400).iloc[300:].drop(columns="pm25")
    new = predict(df, future, horizons=range(1, 4))
    issued = df["pm25"].last_valid_index()
    assert list(new["horizon"]) == [1, 2, 3]
    assert (new["target_time"] == issued + pd.to_timedelta(new["horizon"], unit="h")).all()

    measured = pd.Series([42.0], index=[issued + pd.Timedelta(hours=1)])
    history = update(new.iloc[:0], new, measured)
    again = update(history, new, measured)  # a re-run of the same issue replaces, never duplicates
    assert len(again) == 3
    assert again["measured"].tolist()[0] == 42.0 and again["measured"].isna().sum() == 2
