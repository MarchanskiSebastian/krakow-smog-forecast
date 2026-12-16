# krakow-smog-forecast

**Live chart:** https://marchanskisebastian.github.io/krakow-smog-forecast/

24-hour PM2.5 forecast for Krakow, built on my own hourly dataset collected by
[krakow-air-monitor](https://github.com/MarchanskiSebastian/krakow-air-monitor)
(GIOŚ air quality stations + Open-Meteo weather, fetched every hour by GitHub Actions).

## Run

```bash
pip install -r requirements.txt
python forecast.py --download   # fetch the latest data/air.db
python archive.py               # past heating seasons 2018/19-2025/26 into data/archive.db (~5 min)
python forecast.py              # compare models
python daily.py                 # forecast the next 24 h into forecasts.csv
jupyter notebook analysis.ipynb # analysis and charts
pytest                          # feature checks, no data needed
```

## Daily forecast

GitHub Actions (`.github/workflows/daily.yml`) runs `daily.py` every morning at 06:40 CET:

1. fetches the latest `air.db` and the Open-Meteo weather forecast,
2. trains one gradient boosting model per horizon (1-24 h) on the archive + current season,
3. predicts the next 24 hours from the latest PM2.5 reading, using the **forecast** weather for the target hours,
4. appends the forecast to [`forecasts.csv`](forecasts.csv) and fills in the measured PM2.5 of the hours that
   have passed, so every forecast is scored against reality. The MAE by horizon is in the job summary.
5. writes `docs/data.json` for the [GitHub Pages chart](https://marchanskisebastian.github.io/krakow-smog-forecast/)
   (`docs/index.html`): the last 7 days measured, the forecast and its error so far.

The archive is downloaded once and kept in the Actions cache. Run it by hand from the Actions tab
(*daily forecast* → *Run workflow*) or locally with `python daily.py`.

## Data

- **Current season:** `air.db` from krakow-air-monitor (GIOŚ hourly PM2.5 + Open-Meteo weather).
- **Archive:** `archive.py` downloads October-March of every winter since 2018/19:
  PM2.5 from the GIOŚ archival API (`getDataBySensor`), weather from the Open-Meteo historical API (ERA5).
  Times are CET (UTC+1), as GIOŚ publishes hourly results; from November to March that equals local time.
- **Target:** mean PM2.5 of Al. Krasińskiego and Bulwarowa, only hours where both reported.
  These are the stations with hourly PM2.5 both now and in the archive (Bujaka's archive has 24 h samples only).

## Method

- **Features:** PM2.5 now and 1-12 h earlier, 24 h mean, hour and weekday of the target,
  weather now and at the target hour (wind as a vector).
- **Validation:** time split (train on the first 75% of hours, test on the last 25%), never shuffled.
- **Baselines:** persistence (PM2.5 now, the same hour one day earlier) and the last 24 h mean.
  A model is only useful when it beats both.

## Results

Train: 25,226 h (winters 2018/19 to early 2024/25), test: 8,409 h (from 2024-10-21).

| Model | MAE [µg/m³] |
|---|---|
| Gradient boosting | **11.54** |
| Persistence | 12.36 |
| Ridge | 12.47 |
| Mean of last 24 h | 12.82 |

Gradient boosting beats both baselines by about 7%. With only the 16 days of the current season
it did not (MAE 13.0 vs 7.8): the archive is what makes the model useful.

Average PM2.5 per heating season fell from 37.4 µg/m³ in 2018/19 to 21.6 in 2023/24, after
Krakow's ban on solid fuel heating (September 2019); hours above 25 µg/m³ went from 57% to 29%.

Weather matters (Spearman correlation with PM2.5): wind speed −0.48, temperature −0.33,
pressure +0.27.

## Known limitations

- The weather at the target hour is the observed one (ERA5 in the archive), not a forecast:
  scores are slightly optimistic.
- Archive weather is ERA5 reanalysis, the current season uses Open-Meteo's forecast model data.

## Next steps

- [x] Add archived GIOŚ hourly data from previous winters
- [x] Daily forecast in GitHub Actions, stored and compared with the measurements the next day
- [x] Use the Open-Meteo forecast for the target hour in the live forecast (training still uses observed weather)
- [x] GitHub Pages chart: forecast vs. measurements, live MAE, smog warning above 25 µg/m³
