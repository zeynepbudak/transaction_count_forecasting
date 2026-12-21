# Daily Transaction Volume Forecasting

Forecasting the daily number of transactions of each merchant of a payment company for the next three months, using LightGBM with time series features.

## Business problem

[iyzico](https://www.iyzico.com/) is a Turkish financial technology company that provides payment infrastructure for e-commerce companies, marketplaces and individual users. The goal is to forecast the total number of transactions **per merchant and per day** for the next three months, for example for capacity and liquidity planning.

## Data

Daily data of 7 merchants from 2018-01-01 to 2020-12-31.

| Column | Description |
|---|---|
| `transaction_date` | Date |
| `merchant_id` | Merchant ID |
| `Total_Transaction` | Number of transactions on that day (target) |
| `Total_Paid` | Total amount paid on that day |

> The dataset is private and is not included in this repository.

## Method

**Validation design.** The data are split by time, never randomly:

| Period | Dates | Used for |
|---|---|---|
| Train | 2018-01-01 – 2020-06-30 | Fitting the model |
| Early stopping | 2020-07-01 – 2020-09-30 | Choosing the number of boosting rounds |
| Test | 2020-10-01 – 2020-12-31 | Final evaluation |

After the number of rounds is chosen, the model is refitted on all data before October 2020 and evaluated once on the test period.

**Features**

- **Calendar:** month, day of month, day of year, week of year, day of week, weekend, start and end of month, quarter
- **Special days:** Black Friday and the summer solstice
- **Lags:** the number of transactions 92 to 730 days earlier (e.g. the same weekday one year earlier)
- **Rolling means** over 30 to 365 days and **exponentially weighted means** with different smoothing factors

The forecast covers 92 days. Every history feature is therefore shifted by **at least 92 days**, so the model only uses information that is actually available on the forecast date.

**Model:** LightGBM on the log-transformed number of transactions.

**Metric:** SMAPE (symmetric mean absolute percentage error, in %). The model is compared with a simple baseline that repeats the value of the same weekday one year earlier (*seasonal naive*). A forecasting model is only useful if it beats this baseline.

## How to run

```bash
pip install -r requirements.txt
python forecast.py --data data/iyzico_data.csv          # model only
python forecast.py --data data/iyzico_data.csv --eda    # with a plot of each merchant's daily transactions
```

The script prints the test SMAPE of LightGBM and of the baseline, and saves the results and a feature importance chart in the `output/` folder.

## Tech stack

Python, pandas, NumPy, LightGBM, matplotlib
