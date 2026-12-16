# krakow-smog-forecast

24-hour PM2.5 forecast for Krakow, built on my own hourly dataset collected by
[krakow-air-monitor](https://github.com/MarchanskiSebastian/krakow-air-monitor)
(GIOŚ air quality stations + Open-Meteo weather, fetched every hour by GitHub Actions).

## Run

```bash
pip install -r requirements.txt
python forecast.py --download   # fetch the latest data/air.db, compare models
jupyter notebook analysis.ipynb # analysis and charts
pytest                          # feature checks, no data needed
```

## Method

- **Target:** PM2.5 averaged over the Krakow stations, 24 h after the forecast time.
- **Features:** PM2.5 now and 1-12 h earlier, 24 h mean, hour and weekday of the target,
  weather now and at the target hour (wind as a vector).
- **Validation:** time split (train on the first 75% of hours, test on the last 25%), never shuffled.
- **Baselines:** persistence (PM2.5 now, the same hour one day earlier) and the last 24 h mean.
  A model is only useful when it beats both.

## First results (data from 2026-11-30 to 2026-12-16)

| Model | MAE [µg/m³] |
|---|---|
| Mean of last 24 h | 7.56 |
| Persistence | 8.57 |
| Gradient boosting | 10.81 |
| Ridge | 15.29 |

With 11 days of training data the ML models do not beat the baselines yet. Weather clearly matters
(Spearman correlation with PM2.5: pressure +0.67, temperature −0.62, wind speed −0.55), so the
models should improve as the dataset grows over the heating season.

## Known limitations

- The weather at the target hour is the observed one, not a forecast: scores are slightly optimistic.
- PM2.5 is a plain average of the stations that reported in a given hour.

## Next steps

- [ ] Add archived GIOŚ hourly data from previous winters
- [ ] Daily forecast in GitHub Actions, stored and compared with the measurements the next day
- [ ] Use the Open-Meteo forecast instead of observed weather for the target hour
- [ ] GitHub Pages chart: forecast vs. measurements, live MAE, smog warning above 25 µg/m³
