# NYC Taxi Trip Duration Prediction

Machine Learning course project, Helwan National University, Fall 2026/2027.
**Task type:** Regression (Idea #5, Trip Duration Prediction).

Before a taxi trip starts, we predict how many minutes it will take, using only what is known
at pickup: time, pickup and dropoff locations, passengers and a few trip details.

## Dataset
NYC TLC Yellow Taxi trip records, March 2016, about **12.2 million trips**, 1.9 GB.
Kaggle: [elemento/nyc-yellow-taxi-trip-data](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data), file `yellow_tripdata_2016-03.csv`.

The data is too big for GitHub. Download it into `data/`:
```bash
python -c "import kagglehub; print(kagglehub.dataset_download('elemento/nyc-yellow-taxi-trip-data', path='yellow_tripdata_2016-03.csv'))"
```
Then move the printed file into `data/`.

## Project structure
```
data/                     raw CSV (not on GitHub)
notebooks/trip_duration.ipynb   the full work: cleaning, EDA, models, GridSearch
src/features.py           feature engineering, shared by the notebook and the app
models/                   saved best model (created by the notebook)
reports/                  comparison table, charts and example-prediction script
app/app.py                Streamlit GUI (bonus)
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/trip_duration.ipynb   # run all cells
streamlit run app/app.py                         # after the notebook saved the model
```

## What we did
1. **Cleaning:** hidden missing values (0 coordinates, 0 passengers, invalid rate code 99) turned into NaN and handled; duplicates removed; outliers removed with physical rules (1 min to 3 h, speed under 100 km/h).
2. **Leakage:** removed columns only known after the trip (fare, tip, meter distance, dropoff time).
3. **Features:** hour, weekday, rush hour, haversine and Manhattan distance, bearing, airport flag.
4. **Encoding and scaling:** OneHotEncoder + StandardScaler inside a Pipeline.
5. **Models:** Linear, Polynomial, Ridge, Lasso, KNN, Decision Tree, SVR, plus Random Forest and XGBoost (bonus).
6. **Tuning:** GridSearchCV with 3-fold CV for every model.
7. **Metrics:** MSE, RMSE, MAE, R².

## Results
See `reports/model_comparison.csv` and section 8 of the notebook.

## Team
| Name | Part |
|---|---|
| Othman Ahmed | idea, dataset, sampling, repo and reviews, Streamlit app (bonus) |
| Youssef Ashraf | split, encoding, scaling, new places in the app |
| Ameen Ahmed | data cleaning, cleaning chart |
| Ahmed Wael | GridSearchCV, metrics, example predictions |
| Ahmed Waleed | the models, results chart |
| Adham Yamany | feature engineering, EDA, airport plot |
