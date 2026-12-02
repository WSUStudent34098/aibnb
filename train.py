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

# Command-line options. The defaults give the model harness.py uses,
# since it runs this script with no arguments
parser = argparse.ArgumentParser(description="Train the listing price model")
parser.add_argument(
	"--predictors",
	nargs="+",
	default=["neighbourhood_group", "room_type", "minimum_nights", "number_of_reviews"],
	help="columns used to predict price (default: %(default)s)",
)
parser.add_argument(
	"--room-type-baseline",
	default="Entire home/apt",
	help="room type the other room types are compared against (default: %(default)s)",
)
parser.add_argument(
	"--neighbourhood-group-baseline",
	default="Ballard",
	help="neighbourhood group the other neighbourhood groups are compared against (default: %(default)s)",
)
# On by default, since fitting log(price) gave the lowest MAE in the
# training sweep; --no-log-price fits price itself
parser.add_argument(
	"--log-price",
	action=argparse.BooleanOptionalAction,
	default=True,
	help="fit on log(price) and convert predictions back to dollars, or with --no-log-price fit on price",
)
parser.add_argument(
	"--seed",
	type=int,
	default=437,
	help="random seed for the train/test split; the same seed gives the same split (default: %(default)s)",
)
args = parser.parse_args()

# The categorical columns, each with its baseline: the category the
# others are compared against. Every other column is numeric
baselines = {
	"room_type": args.room_type_baseline,
	"neighbourhood_group": args.neighbourhood_group_baseline,
}

# Read the cleaned data produced by clean.py
df = pd.read_csv("data/listings_clean.csv")

# Check the baseline of each categorical predictor is one of its values,
# since sklearn's own error for a misspelled one is hard to read
for column, baseline in baselines.items():
	values = sorted(df[column].unique())
	if column in args.predictors and baseline not in values:
		parser.error(f"{baseline!r} isn't a {column} value; choose one of: {', '.join(values)}")

# Hold out 20% for testing, stratified by room type and neighbourhood
# group together, so the rare ones of each (hotel and shared rooms,
# Interbay) land in both sets. A combination with fewer than 5 listings
# is too small to reliably put one in the test set, so it's stratified
# with the rest of its room type instead: the shared rooms in Ballard,
# Capitol Hill, Downtown and Other neighborhoods are split as one group.
# The whole table is split, so this works whichever columns are predictors
strata = df["room_type"] + " in " + df["neighbourhood_group"]
strata = strata.where(strata.map(strata.value_counts()) >= 5, df["room_type"])
train, test = train_test_split(
	df, test_size=0.2, random_state=args.seed, stratify=strata
)

# Make sure every room type and every neighbourhood group has at least
# 2 rows in both sets
for column in baselines:
	categories = df[column].unique()
	for name, part in (("train", train), ("test", test)):
		# reindex so a category with no rows still shows up, as 0
		counts = part[column].value_counts().reindex(categories, fill_value=0)
		too_few = counts[counts < 2]
		assert too_few.empty, f"{column} values with fewer than 2 {name} rows: {too_few.to_dict()}"

# Separate the target (price) from the chosen predictors
X_train, y_train = train[args.predictors], train["price"]
X_test, y_test = test[args.predictors], test["price"]

# One-hot encode each categorical predictor and scale the numeric ones.
# Dropping a categorical predictor's baseline column makes the baseline
# the reference the other categories are compared against
transformers = [
	(f"encode_{column}", OneHotEncoder(drop=[baselines[column]]), [column])
	for column in args.predictors
	if column in baselines
]
numeric_columns = [c for c in args.predictors if c not in baselines]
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
