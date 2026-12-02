#!/usr/bin/env python3

# Temporary training sweep: runs train.py with every combination of its options,
# each on several train/test splits, averages the three test metrics it
# prints across the splits, ranks the configurations by those averages,
# and writes them to data/training_sweep_results.csv. Each run happens in its own temporary
# folder, so the saved model harness.py uses (data/model.skops) is never
# overwritten

from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations, product
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

train_path = os.path.abspath("train.py")
clean_path = "data/listings_clean.csv"
results_path = "data/training_sweep_results.csv"

# Every configuration is run once per seed, each seed giving a different
# train/test split, and its metrics are averaged over the runs. Then the
# ranking doesn't hinge on which listings happen to land in one test set.
# More seeds give steadier averages but take proportionally longer
seeds = range(5)

# Same as harness.py: make the cleaned data if it isn't there yet
if not os.path.exists(clean_path):
	print("Cleaning data...\n", flush=True)
	subprocess.run([sys.executable, "clean.py"], check=True)

df = pd.read_csv(clean_path)

# Every column except price can be a predictor. For each categorical
# column, every one of its values can be the baseline, set with the
# train.py option named here. A baseline only matters when its column
# is one of the predictors, so each predictor set runs with every
# combination of baselines for the categorical columns it uses (and
# once, with no baselines, if it uses none). Each of those runs is done
# both fitting price and fitting log(price)
columns = df.columns.drop("price").tolist()
baseline_options = {
	"room_type": "--room-type-baseline",
	"neighbourhood_group": "--neighbourhood-group-baseline",
}
categories = {column: sorted(df[column].unique()) for column in baseline_options}

configs = []
for size in range(1, len(columns) + 1):
	for predictors in combinations(columns, size):
		used = [c for c in predictors if c in baseline_options]
		for chosen in product(*(categories[c] for c in used)):
			baselines = dict(zip(used, chosen))
			for log_price in (False, True):
				configs.append((predictors, baselines, log_price))

# Matches the metric lines train.py prints, e.g. "Test RMSE: $312.96"
metric_line = re.compile(r"Test (R2|RMSE|MAE):\s+\$?(\S+)")

def run(predictors, baselines, log_price, seed):
	"""Train with one configuration on one seed's split and return its test metrics"""
	args = ["--predictors", *predictors, "--seed", str(seed)]
	for column, baseline in baselines.items():
		args += [baseline_options[column], baseline]
	# Always say which to fit, rather than relying on train.py's default
	args.append("--log-price" if log_price else "--no-log-price")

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

# Run every configuration with every seed in parallel; each run is a
# separate process
runs = [(*config, seed) for config in configs for seed in seeds]
results = []
with ThreadPoolExecutor(max_workers=os.cpu_count() or 1) as pool:
	futures = {pool.submit(run, *r): r for r in runs}
	for done, future in enumerate(as_completed(futures), 1):
		predictors, baselines, log_price, _ = futures[future]
		results.append({
			"predictors": " ".join(predictors),
			"room type baseline": baselines.get("room_type", "-"),
			"neighbourhood group baseline": baselines.get("neighbourhood_group", "-"),
			"log price": "yes" if log_price else "no",
			**future.result(),
		})
		print(f"\r{done}/{len(runs)} runs done", end="", flush=True)
print("\n")

# Average each configuration's metrics over its seeds. Runs finish in any
# order, and the order floats are added in can change the last digit, so
# round to the precision train.py prints; that way configurations with
# identical scores on every seed still tie
table = (
	pd.DataFrame(results)
	.groupby(
		["predictors", "room type baseline", "neighbourhood group baseline", "log price"],
		as_index=False,
	)[["R2", "RMSE", "MAE"]]
	.mean()
	.round({"R2": 4, "RMSE": 2, "MAE": 2})
)

# Rank each metric separately (1 = best): higher R2 is better, lower RMSE
# and MAE are better. Tied scores share the better rank
table["R2 rank"] = table["R2"].rank(ascending=False, method="min").astype(int)
table["RMSE rank"] = table["RMSE"].rank(method="min").astype(int)
table["MAE rank"] = table["MAE"].rank(method="min").astype(int)

# Overall order: the average of the three ranks, best first
table["avg rank"] = table[["R2 rank", "RMSE rank", "MAE rank"]].mean(axis=1).round(2)
table = table.sort_values(["avg rank", "R2"], ascending=[True, False])

table.to_csv(
	results_path,
	index=False,
	columns=[
		"avg rank", "R2", "R2 rank", "RMSE", "RMSE rank", "MAE", "MAE rank",
		"log price", "room type baseline", "neighbourhood group baseline", "predictors",
	],
)
print(
	f"Wrote {len(table)} configurations, metrics averaged over {len(seeds)} seeds "
	f"and ranked by average rank, to {results_path}"
)
