#!/usr/bin/env python3

# Temporary harness: runs train.py with every combination of its options
# and ranks the results by the three test metrics it prints. Each run
# happens in its own temporary folder, so the saved model harness.py
# uses (data/model.skops) is never overwritten

from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

train_path = os.path.abspath("train.py")
clean_path = "data/listings_clean.csv"

# Same as harness.py: make the cleaned data if it isn't there yet
if not os.path.exists(clean_path):
	print("Cleaning data...\n", flush=True)
	subprocess.run([sys.executable, "clean.py"], check=True)

df = pd.read_csv(clean_path)

# Every column except price can be a predictor, and every room type can
# be the baseline. The baseline only matters when room type is one of
# the predictors, so other predictor sets run once with no baseline.
# Each of those runs is done both fitting price and fitting log(price)
columns = df.columns.drop("price").tolist()
room_types = sorted(df["room_type"].unique())

configs = []
for size in range(1, len(columns) + 1):
	for predictors in combinations(columns, size):
		baselines = room_types if "room_type" in predictors else [None]
		for baseline in baselines:
			for log_price in (False, True):
				configs.append((predictors, baseline, log_price))

# Matches the metric lines train.py prints, e.g. "Test RMSE: $312.96"
metric_line = re.compile(r"Test (R2|RMSE|MAE):\s+\$?(\S+)")

def run(predictors, baseline, log_price):
	"""Train with one configuration and return its test metrics"""
	args = ["--predictors", *predictors]
	if baseline is not None:
		args += ["--baseline", baseline]
	if log_price:
		args.append("--log-price")

	with tempfile.TemporaryDirectory() as tmp:
		# train.py reads and writes under data/, relative to where it runs
		os.mkdir(os.path.join(tmp, "data"))
		shutil.copy(clean_path, os.path.join(tmp, "data"))
		result = subprocess.run(
			[sys.executable, train_path, *args],
			cwd=tmp, capture_output=True, text=True,
		)

	if result.returncode != 0:
		raise RuntimeError(f"train.py {' '.join(args)} failed:\n{result.stderr}")

	metrics = {name: float(value) for name, value in metric_line.findall(result.stdout)}
	if len(metrics) != 3:
		raise RuntimeError(f"couldn't read metrics from train.py {' '.join(args)}:\n{result.stdout}")
	return metrics

# Run the configurations in parallel; each one is a separate process
results = []
with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
	futures = {pool.submit(run, *config): config for config in configs}
	for done, future in enumerate(as_completed(futures), 1):
		predictors, baseline, log_price = futures[future]
		results.append({
			"predictors": " ".join(predictors),
			"baseline": baseline or "-",
			"log price": "yes" if log_price else "no",
			**future.result(),
		})
		print(f"\r{done}/{len(configs)} runs done", end="", flush=True)
print("\n")

table = pd.DataFrame(results)

# Rank each metric separately (1 = best): higher R2 is better, lower RMSE
# and MAE are better. Tied scores share the better rank
table["R2 rank"] = table["R2"].rank(ascending=False, method="min").astype(int)
table["RMSE rank"] = table["RMSE"].rank(method="min").astype(int)
table["MAE rank"] = table["MAE"].rank(method="min").astype(int)

# Overall order: the average of the three ranks, best first
table["avg rank"] = table[["R2 rank", "RMSE rank", "MAE rank"]].mean(axis=1)
table = table.sort_values(["avg rank", "R2"], ascending=[True, False])

print(f"{len(table)} configurations, ranked by average rank across the three metrics:\n")
print(table.to_string(
	index=False,
	columns=["avg rank", "R2", "R2 rank", "RMSE", "RMSE rank", "MAE", "MAE rank", "log price", "baseline", "predictors"],
	formatters={
		"avg rank": "{:.2f}".format,
		"R2": "{:.4f}".format,
		"RMSE": "${:.2f}".format,
		"MAE": "${:.2f}".format,
	},
))
