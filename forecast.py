"""PM2.5 forecast for Krakow, 24 h ahead, from the data collected by krakow-air-monitor.

Usage:
    python forecast.py --download   # fetch the latest data/air.db from krakow-air-monitor
    python archive.py               # optional: past winters into data/archive.db (see archive.py)
    python forecast.py              # build features, compare models on a time split, print MAE
"""
import argparse
import sqlite3
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DB_PATH = Path(__file__).parent / "data" / "air.db"
ARCHIVE_PATH = Path(__file__).parent / "data" / "archive.db"
# Krasińskiego and Bulwarowa: the stations with hourly PM2.5 both now and in the archive
# (Bujaka's archive has only 24 h samples), so the target means the same thing in every year.
STATIONS = (400, 402)
DB_URL = "https://raw.githubusercontent.com/MarchanskiSebastian/krakow-air-monitor/main/data/air.db"
HORIZON = 24  # hours ahead
WEATHER = ["temperature_2m", "wind_speed_10m", "relative_humidity_2m", "pressure_msl", "precipitation"]
WEATHER_ALL = WEATHER[:2] + ["wind_direction_10m"] + WEATHER[2:]  # column order of the weather table


def download(path=DB_PATH):
    path.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(DB_URL, path)


def read_db(path):
    """Hourly PM2.5 mean of STATIONS (only hours where all of them reported) joined with the weather."""
    ids = ",".join(map(str, STATIONS))
    with sqlite3.connect(path) as db:
        pm = pd.read_sql(f"SELECT timestamp, AVG(value) AS pm25 FROM measurements "
                         f"WHERE param = 'PM2.5' AND station_id IN ({ids}) GROUP BY timestamp "
                         f"HAVING COUNT(DISTINCT station_id) = {len(STATIONS)}", db, parse_dates=["timestamp"])
        weather = pd.read_sql("SELECT * FROM weather", db, parse_dates=["timestamp"])
    return pm.merge(weather, on="timestamp", how="outer").set_index("timestamp")


def load(path=DB_PATH, archive=ARCHIVE_PATH):
    """air.db plus data/archive.db when it exists; on overlapping hours air.db wins."""
    frames = [read_db(p) for p in (archive, path) if p.exists()]
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Regular hourly index: a missing hour becomes NaN instead of silently shifting the lags.
    return df.asfreq("h")


def features(df, horizon=HORIZON, dropna=True):
    """One row per hour t: what is known at t, plus the weather at t + horizon, and the target y = PM2.5(t + horizon).

    The weather at t + horizon is the observed one: in production (daily.py) it is the Open-Meteo forecast,
    so the scores here are slightly optimistic (a perfect weather forecast). dropna=False keeps rows whose
    target is still unknown, which is the row a live forecast is made from.
    """
    x = pd.DataFrame(index=df.index)
    for lag in (0, 1, 3, 6, 12):  # with a 24 h horizon, lag 0 is the same hour as the target, one day earlier
        x[f"pm25_lag{lag}"] = df["pm25"].shift(lag)
    x["pm25_mean24"] = df["pm25"].rolling(24, min_periods=12).mean()
    target_time = df.index + pd.Timedelta(hours=horizon)
    x["hour"] = target_time.hour
    x["weekday"] = target_time.day_of_week
    for col in WEATHER:
        x[f"{col}_now"] = df[col]
        x[f"{col}_target"] = df[col].shift(-horizon)
    # Wind as a vector: 350 and 10 degrees are neighbours.
    rad = np.deg2rad(df["wind_direction_10m"].shift(-horizon))
    x["wind_u_target"] = np.sin(rad) * x["wind_speed_10m_target"]
    x["wind_v_target"] = np.cos(rad) * x["wind_speed_10m_target"]
    x["y"] = df["pm25"].shift(-horizon)
    return x.dropna() if dropna else x


def make_model():
    return HistGradientBoostingRegressor(max_depth=3, random_state=0)


def evaluate(x, test_share=0.25):
    """MAE of each model on the last `test_share` of the time range (no shuffling: never train on the future)."""
    split = int(len(x) * (1 - test_share))
    train, test = x.iloc[:split], x.iloc[split:]
    cols = [c for c in x.columns if c != "y"]
    predictions = {
        "persistence (PM2.5 now = same hour)": test["pm25_lag0"],
        "mean of last 24 h": test["pm25_mean24"],
    }
    for name, model in (("ridge", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
                        ("gradient boosting", make_model())):
        model.fit(train[cols], train["y"])
        predictions[name] = model.predict(test[cols])
    scores = pd.Series({name: mean_absolute_error(test["y"], p) for name, p in predictions.items()}, name="MAE")
    return scores.sort_values(), len(train), len(test)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="fetch data/air.db first")
    args = parser.parse_args()
    if args.download or not DB_PATH.exists():
        download()
    df = load()
    x = features(df)
    print(f"Data {df.index.min()} -> {df.index.max()}, {len(x)} usable hours")
    scores, n_train, n_test = evaluate(x)
    print(f"Train {n_train} h, test {n_test} h, PM2.5 MAE in ug/m3:")
    print(scores.round(2).to_string())


if __name__ == "__main__":
    main()
