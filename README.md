# aibnb - A school project
## Cleaning
### Keep only relevant columns:
| Preserved Columns |
| :---: |
| latitude |
| longitude |
| room_type |
| price |
| minimum_nights |
| number_of_reviews |
### Keep any rows that have NO empty values
This means any row with an empty value in any of the above columns will be removed.
### Keep any coordinates greater than 0.001 precision
This precision is "Same Street" accuracy, excluding values that are not even close to the true address.
### Remove any coordinates not in Seattle
We are looking only within Seattle boundaries. The included "geojson" is an official Seattle document.
### Sort and keep all unique rows
Once all rows are sorted, they are checked for uniqueness. Any duplicate rows are deleted, as well as any rows differing by only one column.
If a row differs by one column, all rows detected are deleted. The loss is minimal, and it logs to STDOUT which rows are removed.
### Ingestion
Once the CSV file is processed, the data can be directly ingested into a database. This has been tested, showing zero errors so far.

## Training  
### Load cleaned data from cleaning step
Each run of `train.py` trains one model. The training process loads from a pre-cleaned file to avoid duplicating work shared between models.  
### Training options
`train.py` takes command-line options that change how the model is trained. Run with no options, it trains the original model, which is how `harness.py` runs it.

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--predictors` | `latitude longitude room_type minimum_nights number_of_reviews` | Columns used to predict price |
| `--baseline` | `"Entire home/apt"` | Room type the other room types are compared against. Ignored when room type isn't a predictor |
| `--log-price` | off | Fit log(price) instead of price |
| `--seed` | `437` | Random seed for the train/test split |

For example:
```
python train.py --predictors room_type minimum_nights number_of_reviews --log-price
```
### Separate target from predictors  
The model targets price based on the predictor columns chosen with `--predictors`. By default these are all the other preserved columns.  
### Partition training and test data  
80% of the data is for training and 20% is for testing, and the split is partitioned on room type. This split was chosen such that the rarest room types are guaranteed to have at least 2 elements in the test set, as the rarest room type (shared room) has only 10 entries in the clean dataset. Which listings land in each set depends on `--seed`: the same seed always gives the same split.
### Enumerate room type  
When room type is a predictor, each room type except the baseline is trained as a 0/1 indicator, and the coefficients on them are the price adjustments for their room type compared to the baseline. The baseline is Entire home/apt unless `--baseline` names another. Changing the baseline only changes what the coefficients are measured against, not the predictions: the training sweep gets identical scores for every baseline.  
### Fit price or log(price)
By default the model fits price directly. With `--log-price` it fits log(price) instead, so each predictor changes the price by a percentage rather than by a fixed dollar amount. Its predictions are converted back with exp, so it still predicts prices in dollars.
### Train and score  
The model is trained and scored on the test set, and three metrics are printed to the console: R2 (the share of price variation explained), and RMSE and MAE (typical error in dollars, with RMSE punishing big misses more). The training sweep below uses these metrics to compare training options.  
### Save the model to a file
The model is then saved to a file for the harness to utilize, to avoid retraining the model for each interactive prediction made by the user. Every run of `train.py` overwrites this file, so running it with options replaces the model `harness.py` uses. Run `python train.py` with no options to restore the original model.

## Training sweep
`training_sweep.py` trains a model with every combination of the training options and ranks them, to find which options give the best model. Run it with `python training_sweep.py`.
### Configurations
- Every combination of the five predictor columns (31 in all)
- When room type is a predictor, each of the four room types as the baseline
- Each of those fit on both price and log(price)

That gives 158 configurations.
### Average over several splits
Each configuration is trained on 5 different train/test splits (seeds 0 to 4), and its metrics are averaged, so the ranking doesn't depend on which listings happen to land in one test set. The 790 runs happen in parallel, each in its own temporary folder, so the sweep never overwrites the saved model.
### Rank
Each metric is ranked separately, with 1 as the best: higher R2 is better, and lower RMSE and MAE are better. Tied scores share the better rank. Configurations are ordered by the average of their three ranks and written to `data/training_sweep_results.csv`.
### Results
| Predictors | Fit | R2 | RMSE | MAE | Average rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| room_type, minimum_nights, number_of_reviews | price | 0.0805 | $186.38 | $99.24 | 27.33 (best) |
| all five (the original model) | price | 0.0799 | $186.44 | $99.36 | 38.00 |
| room_type, minimum_nights, number_of_reviews | log(price) | 0.0575 | $188.75 | $88.91 | 43.67 |

- The best configuration drops latitude and longitude, but the original model scores almost the same, so location adds little.
- Fitting log(price) gives the lowest MAE, but a lower R2 and higher RMSE: it is closer on most listings, but misses by more on some.
- Room type matters most. Every configuration that uses it ranks above every configuration that doesn't.
- Even the best configuration explains only about 8% of the variation in price, so these columns alone predict price poorly.