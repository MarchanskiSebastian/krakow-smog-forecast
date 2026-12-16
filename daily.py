"""Daily run: forecast PM2.5 for the next 24 hours and score the earlier forecasts.

    python daily.py

1. Fetch the latest air.db and the Open-Meteo weather forecast for the next days.
2. For each horizon 1..24 h train a gradient boosting model on air.db + archive.db and predict from the
   latest hour with PM2.5 (weather at the target hour = the forecast, as it will be in reality).
3. Append the forecast to forecasts.csv and fill in the measured PM2.5 of every forecast hour that has passed.
4. Print the MAE of all scored forecasts (also to the GitHub Actions job summary).
5. Write docs/data.json for the GitHub Pages chart (docs/index.html).
"""
import json
import os
from pathlib import Path

import pandas as pd
import requests

from forecast import WEATHER_ALL, download, features, load, make_model

FORECASTS = Path(__file__).parent / "forecasts.csv"
PAGE_DATA = Path(__file__).parent / "docs" / "data.json"
PAGE_DAYS = 7  # measured history shown on the page
METEO = "https://api.open-meteo.com/v1/forecast"
LAT, LON = 50.0614, 19.9366
HORIZONS = range(1, 25)
ALERT = 25.0  # ug/m3, same threshold as krakow-air-monitor


def weather_forecast():
    h = requests.get(METEO, params={"latitude": LAT, "longitude": LON, "hourly": ",".join(WEATHER_ALL),
                                    "timezone": "Europe/Warsaw", "forecast_days": 3}, timeout=30).json()["hourly"]
    return pd.DataFrame({v: h[v] for v in WEATHER_ALL}, index=pd.to_datetime(h["time"]))


def predict(df, future_weather, horizons=HORIZONS):
    """Forecast rows (issued_at, target_time, horizon, predicted) made from the last hour with PM2.5 in df."""
    issued = df["pm25"].last_valid_index()
    future = future_weather[future_weather.index > df.index[-1]]
    full = pd.concat([df, future]).asfreq("h")  # observed weather up to now, forecast after
    rows = []
    for h in horizons:
        x = features(full, h, dropna=False)
        cols = [c for c in x.columns if c != "y"]
        row = x.loc[[issued], cols]
        if row.isna().any(axis=None):  # e.g. no weather forecast that far: skip this horizon
            continue
        train = x.dropna()
        model = make_model().fit(train[cols], train["y"])
        rows.append({"issued_at": issued, "target_time": issued + pd.Timedelta(hours=h), "horizon": h,
                     "predicted": round(float(model.predict(row)[0]), 1)})
    return pd.DataFrame(rows)


def update(old, new, measured):
    """Merge new forecasts into the history (a re-run replaces the same issue) and fill in measured PM2.5."""
    out = pd.concat([old, new]).drop_duplicates(["issued_at", "horizon"], keep="last")
    out["measured"] = out["target_time"].map(measured.round(1))
    return out.sort_values(["issued_at", "horizon"]).reset_index(drop=True)


def summary(history):
    scored = history.dropna(subset=["measured"])
    latest = history[history["issued_at"] == history["issued_at"].max()]
    peak = latest.loc[latest["predicted"].idxmax()]
    lines = [f"## PM2.5 forecast issued {latest['issued_at'].iloc[0]:%Y-%m-%d %H:%M}",
             f"Peak {peak['predicted']} ug/m3 at {peak['target_time']:%Y-%m-%d %H:%M}"
             + (f" (above the {ALERT:g} ug/m3 alert threshold)" if peak["predicted"] > ALERT else "")]
    if len(scored):
        mae = (scored["predicted"] - scored["measured"]).abs()
        by = mae.groupby(pd.cut(scored["horizon"], [0, 6, 12, 18, 24])).mean().round(2)
        lines += [f"Scored forecasts: {len(scored)} hours, MAE {mae.mean():.2f} ug/m3",
                  "| horizon | MAE |", "|---|---|"] + [f"| {k} h | {v} |" for k, v in by.items()]
    return "\n".join(lines)


def page_data(history, measured, days=PAGE_DAYS):
    """Hourly series aligned on one time axis: measured PM2.5, and per hour the most recent forecast of it."""
    latest_issue = history["issued_at"].max()
    start = latest_issue - pd.Timedelta(days=days)
    hours = pd.date_range(start, history["target_time"].max(), freq="h")
    forecast = (history.sort_values("issued_at").drop_duplicates("target_time", keep="last")
                .set_index("target_time")["predicted"])
    scored = history.dropna(subset=["measured"])
    err = (scored["predicted"] - scored["measured"]).abs()

    def series(s):
        s = s.reindex(hours)
        return [None if pd.isna(v) else round(float(v), 1) for v in s]

    upcoming = history[history["issued_at"] == latest_issue]
    peak = upcoming.loc[upcoming["predicted"].idxmax()]
    return {
        "issued_at": f"{latest_issue:%Y-%m-%d %H:%M}",
        "threshold": ALERT,
        "hours": [f"{h:%Y-%m-%d %H:%M}" for h in hours],
        "measured": series(measured),
        "forecast": series(forecast),
        "peak": {"time": f"{peak['target_time']:%Y-%m-%d %H:%M}", "value": float(peak["predicted"])},
        "mae": round(float(err.mean()), 2) if len(err) else None,
        "scored_hours": int(len(err)),
    }


def main():
    download()
    df = load()
    # Measured target, defined as in training: mean of STATIONS where all reported
    measured = df["pm25"].dropna()
    new = predict(df, weather_forecast())
    old = pd.read_csv(FORECASTS, parse_dates=["issued_at", "target_time"]) if FORECASTS.exists() else new.iloc[:0]
    history = update(old, new, measured)
    history.to_csv(FORECASTS, index=False, date_format="%Y-%m-%d %H:%M")
    PAGE_DATA.parent.mkdir(exist_ok=True)
    PAGE_DATA.write_text(json.dumps(page_data(history, measured)), encoding="utf-8")
    text = summary(history)
    print(text)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
