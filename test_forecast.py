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
