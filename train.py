#!/usr/bin/env python3

import argparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import skops.io as sio

# Command-line options. The defaults reproduce the original model, so
# harness.py, which runs this script with no arguments, is unaffected
parser = argparse.ArgumentParser(description="Train the listing price model")
parser.add_argument(
	"--predictors",
	nargs="+",
	default=["latitude", "longitude", "room_type", "minimum_nights", "number_of_reviews"],
	help="columns used to predict price (default: %(default)s)",
)
parser.add_argument(
	"--baseline",
	default="Entire home/apt",
	help="room type the other room types are compared against (default: %(default)s)",
)
parser.add_argument(
	"--log-price",
	action="store_true",
	help="fit on log(price) and convert predictions back to dollars (default: fit on price)",
)
parser.add_argument(
	"--seed",
	type=int,
	default=437,
	help="random seed for the train/test split; the same seed gives the same split (default: %(default)s)",
)
args = parser.parse_args()

# Read the cleaned data produced by clean.py
df = pd.read_csv("data/listings_clean.csv")

# Hold out 20% for testing, stratified by room type so the rare
# hotel and shared rooms land in both sets. The whole table is split,
# so this works even when room type isn't one of the predictors
train, test = train_test_split(
	df, test_size=0.2, random_state=args.seed, stratify=df["room_type"]
)

# Make sure every room type has at least 2 rows in both sets
room_types = df["room_type"].unique()
for name, part in (("train", train), ("test", test)):
	# reindex so a room type with no rows still shows up, as 0
	counts = part["room_type"].value_counts().reindex(room_types, fill_value=0)
	too_few = counts[counts < 2]
	assert too_few.empty, f"room types with fewer than 2 {name} rows: {too_few.to_dict()}"

# Separate the target (price) from the chosen predictors
X_train, y_train = train[args.predictors], train["price"]
X_test, y_test = test[args.predictors], test["price"]

# Every predictor except room type is numeric
numeric_columns = [c for c in args.predictors if c != "room_type"]

# One-hot encode room type (if it's a predictor) and scale the numeric
# columns. Dropping the baseline room type's column makes it the
# reference the other room types are compared against
transformers = []
if "room_type" in args.predictors:
	transformers.append(("encode", OneHotEncoder(drop=[args.baseline]), ["room_type"]))
transformers.append(("scale", StandardScaler(), numeric_columns))
prep = ColumnTransformer(transformers)

# With --log-price the regression fits log(price), and its predictions
# are passed through exp, so the model still predicts prices in dollars
regressor = LinearRegression()
if args.log_price:
	regressor = TransformedTargetRegressor(regressor=regressor, func=np.log, inverse_func=np.exp)

# Preprocessing followed by linear regression
model = Pipeline([
	("prep", prep),
	("model", regressor),
])

# Train the model; the encoder and scaler learn only from the training rows
model.fit(X_train, y_train)

# Predict prices for the held-out test set
y_pred = model.predict(X_test)

# Score the predictions: R2 is the share of price variation explained,
# RMSE and MAE are typical errors in dollars (RMSE punishes big misses more)
print(f"Test R2:   {r2_score(y_test, y_pred):.4f}")
print(f"Test RMSE: ${root_mean_squared_error(y_test, y_pred):.2f}")
print(f"Test MAE:  ${mean_absolute_error(y_test, y_pred):.2f}")

# Save the whole pipeline, not just the regression, so the fitted encoder
# and scaler go with it and the file can predict from raw listing columns
sio.dump(model, "data/model.skops")
