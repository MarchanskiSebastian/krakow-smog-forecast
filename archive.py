"""Download past heating seasons (October-March) into data/archive.db, same tables as air.db.

    python archive.py                  # winters 2018/19 to 2025/26
    python archive.py --first 2022     # from winter 2022/23 on

PM2.5: GIOŚ archival API, hourly sensors of the stations in forecast.STATIONS.
Weather: Open-Meteo historical API (ERA5 reanalysis). Both in CET (UTC+1, no summer time), which is what
GIOŚ uses for hourly results; from November to March that equals Warsaw local time used by air.db.
Re-running is safe: rows are keyed like in air.db and inserted with INSERT OR IGNORE.
"""
import argparse
import sqlite3
import time

import requests

from forecast import ARCHIVE_PATH, STATIONS, WEATHER_ALL

GIOS = "https://api.gios.gov.pl/pjp-api/v1/rest"
METEO = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = 50.0614, 19.9366  # same point as krakow-air-monitor

SCHEMA = """
CREATE TABLE IF NOT EXISTS measurements (
    station_id INTEGER NOT NULL, station_name TEXT, param TEXT NOT NULL,
    timestamp TEXT NOT NULL, value REAL NOT NULL, UNIQUE (station_id, param, timestamp));
CREATE TABLE IF NOT EXISTS weather (
    timestamp TEXT NOT NULL UNIQUE, temperature_2m REAL, wind_speed_10m REAL, wind_direction_10m REAL,
    relative_humidity_2m REAL, pressure_msl REAL, precipitation REAL);
"""


def get(url, params, retries=3):
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.ok:
                return r.json()
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == retries:
                raise
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()


def items(payload):
    return next(v for v in payload.values() if isinstance(v, list))


def hourly_sensors(station_id):
    """PM2.5 sensors of a station; pm25() keeps only their 1-hour results (codes ending in -1g)."""
    return [s["Identyfikator stanowiska"] for s in items(get(f"{GIOS}/station/sensors/{station_id}", {}))
            if s["Wskaźnik - kod"] == "PM2.5"]


def pm25(sensor, date_from, date_to):
    rows, page, pages = [], 0, 1
    while page < pages:
        payload = get(f"{GIOS}/archivalData/getDataBySensor/{sensor}",
                      {"dateFrom": date_from, "dateTo": date_to, "size": 500, "page": page})
        pages = payload.get("totalPages", 0)
        rows += [d for d in items(payload) if d["Kod stanowiska"].endswith("-1g") and d["Wartość"] is not None]
        page += 1
    return rows


def weather(start, end):
    h = get(METEO, {"latitude": LAT, "longitude": LON, "start_date": start, "end_date": end,
                    "hourly": ",".join(WEATHER_ALL), "timezone": "Etc/GMT-1"})["hourly"]  # Etc/GMT-1 = UTC+1
    return [(t.replace("T", " ") + ":00", *(h[v][i] for v in WEATHER_ALL)) for i, t in enumerate(h["time"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", type=int, default=2018, help="first winter, e.g. 2018 = Oct 2018 - Mar 2019")
    parser.add_argument("--last", type=int, default=2025, help="last winter (default 2025 = Oct 2025 - Mar 2026)")
    args = parser.parse_args()
    ARCHIVE_PATH.parent.mkdir(exist_ok=True)
    sensors = {sid: hourly_sensors(sid) for sid in STATIONS}
    with sqlite3.connect(ARCHIVE_PATH) as db:
        db.executescript(SCHEMA)
        for year in range(args.first, args.last + 1):
            start, end = f"{year}-10-01", f"{year + 1}-03-31"
            m = []
            for sid, ids in sensors.items():
                for sensor in ids:
                    m += [(sid, d["Nazwa stacji"], "PM2.5", d["Data"], d["Wartość"])
                          for d in pm25(sensor, f"{start} 00:00", f"{end} 23:00")]
            w = weather(start, end)
            db.executemany("INSERT OR IGNORE INTO measurements VALUES (?, ?, ?, ?, ?)", m)
            db.executemany("INSERT OR IGNORE INTO weather VALUES (?, ?, ?, ?, ?, ?, ?)", w)
            db.commit()
            print(f"winter {year}/{(year + 1) % 100:02d}: {len(m)} PM2.5 rows, {len(w)} weather hours")


if __name__ == "__main__":
    main()
