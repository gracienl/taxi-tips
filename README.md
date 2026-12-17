# Predicting Recorded Tips for NYC Yellow Taxi Trips

DATA 400 capstone project by Gracie Nguyen, Linh Nguyen, and Leah Ho.

How accurately can trip details predict the recorded tip percentage for card-paid NYC yellow taxi rides in February and December 2025, and which details help most? The project compares gradient boosting with historical tip rates by pickup zone and hour. It also tests whether the month improves predictions and whether ordered logistic regression helps predict broader tip ranges.

## Data Sources and Access

The NYC Taxi & Limousine Commission (TLC) publishes the monthly Yellow Taxi Trip Records and the Taxi Zone Lookup. Each row in the trip data represents one ride. The study uses February and December of 2022, 2023, 2024, and 2025. Taxi zone IDs link trips to geographic labels in the lookup. [TLC Trip Record Data and Taxi Zone Lookup](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)

Use the repository copies to reproduce the submitted results. If you need to restore the inputs, download the eight Yellow Taxi Parquet files and the Taxi Zone Lookup CSV from the TLC page. Place them in `data/`. Keep the trip filenames in the form `yellow_tripdata_YYYY-MM.parquet` and name the lookup `taxi_zone_lookup.csv`.

The inputs are publicly available trip records. The project reports results in aggregate. TLC defines payment code 1 as credit card and code 0 as Flex Fare. The analysis keeps only code 1. Cash tips are unobserved, so a zero recorded tip can represent either no tip or a cash tip. The larger share of Flex Fare records in 2025 matters when comparing the trips retained across years. [TLC Yellow Taxi Data Dictionary](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf) · [NYC.gov Terms of Use](https://www.nyc.gov/main/terms-of-use)

## Setup

From the repository root, create a Python 3.12 environment. The example uses a macOS or Linux shell.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab pandas numpy pyarrow scipy "scikit-learn>=1.4" matplotlib threadpoolctl
jupyter lab
```

Run the notebooks from the repository root or the `notebooks/` folder with the Python kernel from this environment.

## Reproduce the Analysis

1. Run all cells in [Clean Data](notebooks/clean%20data.ipynb). It cleans the eight monthly inputs and randomly samples 250,000 eligible trips per month with seed 42. It writes the samples to `data/sample/` and the payment and daily volume counts to `data/processed/`. The notebook prints a cleaning log with the number of rows remaining after each filter.
2. Run all cells in [EDA](notebooks/EDA.ipynb). It explores February and December 2022 through 2024 using the monthly samples for tip patterns, raw records for payment counts, and all eligible card-paid trips for daily volume. It exports five PNGs to `figures/`.
3. Run all cells in [Full Model](notebooks/full%20model.ipynb). It trains candidates on 2022 and 2023, validates on 2024, refits on the 1.5 million sampled trips through 2024, and tests on February and December 2025. It compares tip ranges on the 500,000-trip test sample and also scores tip-percentage predictions on all 4.81 million eligible 2025 trips. Model tables and figures appear in the notebook outputs. The full-data scoring step reads the two raw 2025 files and may take longer than the sampled evaluations.

The notebooks regenerate the sample Parquet files, the two EDA count CSVs, and the EDA charts at their existing paths.

## Cleaning and Variables

Trips must start in the source month and be coded as credit card. Cleaning requires a finite positive fare, distance, and pre-tip charge, as well as a finite nonnegative tip. Trips must last from 1 minute through 24 hours, average at most 80 mph, and have pickup and drop-off IDs outside the lookup's unknown or outside-NYC codes 264 and 265. Tips above 100% of the pre-tip charge are retained and flagged for sensitivity checks.

| Fields | Meaning and units |
| --- | --- |
| `tpep_pickup_datetime`, `tpep_dropoff_datetime` | Recorded trip start and end timestamps. Pickup time supplies the date, hour, day of week, and month. |
| `PULocationID`, `DOLocationID` | Categorical pickup and drop-off taxi zone IDs. |
| `trip_distance`, `duration_min`, `speed_mph` | Trip distance in miles, elapsed time in minutes, and average speed in miles per hour. |
| `fare_amount`, `tip_amount`, `total_amount` | Recorded fare, tip, and total charge in US dollars. The tip and total are used to compute the outcome and are excluded from the predictors. |
| `congestion_surcharge`, `cbd_congestion_fee` | Separate dollar amounts. The model uses the congestion surcharge. The CBD fee field was introduced in 2025, is stored as missing in earlier files, and is excluded from the predictors. |
| `tip_pct_total`, `tip_pct` | Primary outcome is `100 * tip_amount / (total_amount - tip_amount)`. The fare-only measure `100 * tip_amount / fare_amount` is used for EDA comparisons. |
| `tip_over_100_pct`, `zero_tip`, `is_december` | Flags for a tip above the full pre-tip charge, a zero recorded tip, and a December pickup. The month flag is added in the modeling notebook. |

Required numeric values are screened during cleaning. Missing optional values remain missing where applicable. A recorded tip of zero stays in the analysis. During prediction, boosting handles previously unseen zone categories as missing, and the historical benchmarks fall back to the overall training mean or median when a pickup zone and hour combination is absent.

The final boosting models use absolute-error loss, up to 63 leaves per tree, and at least 100 trips per leaf. The ordered model uses four ranges: no recorded tip, positive tip below 20%, 20% to under 35%, and 35% or more. Uncertainty intervals use 10,000 paired resamples of whole pickup days, drawn within each month. The sampling and modeling setup uses seed 42.

## File Organization

| Path | Contents |
| --- | --- |
| `notebooks/` | Cleaning, EDA, and the complete model and evaluation notebooks. |
| `data/` | Eight raw monthly Parquet files and the TLC Taxi Zone Lookup. |
| `data/sample/` | Monthly cleaned trip samples used by the EDA and model notebooks. |
| `data/processed/` | `eda_payment_counts.csv` and `eda_daily_volume.csv` are generated by Clean Data and used by EDA. The other aggregate CSVs are outside the current notebook workflow. |
| `figures/` | Five EDA charts generated by the EDA notebook. |

## Main Results

On all eligible February and December 2025 trips, boosting without the month indicator achieved a mean absolute error of **4.34 percentage points**, compared with **4.47** for the historical median and **5.09** for the historical mean. The gain over the median was **0.135 points** with a **95% interval of 0.123 to 0.147**. The December indicator changed overall error very little. Shuffling the congestion surcharge increased validation error the most, while removing pickup zone increased error the most after retraining.

On the sampled 2025 trips, ordered logistic regression classified **61.47%** of tip ranges correctly, compared with **59.83%** for boosting predictions grouped into ranges. Both approaches struggled with the highest range. The conclusions apply to recorded tips on eligible card-paid yellow taxi trips in the two months studied.
