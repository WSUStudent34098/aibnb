# aibnb - A school project
## Cleaning
### Keep only relevant columns:
| Preserved Columns |
| :---: |
| neighbourhood_group |
| room_type |
| price |
| minimum_nights |
| number_of_reviews |

Latitude and longitude aren't preserved, since neighbourhood group gives each listing's location, but the cleaning steps below still use them.
### Keep any rows that have NO empty values
This means any row with an empty value in any of the above columns, or in latitude or longitude, will be removed.
### Keep any coordinates greater than 0.001 precision
This precision is "Same Street" accuracy, excluding values that are not even close to the true address.
### Remove any coordinates not in Seattle
We are looking only within Seattle boundaries. The included "geojson" is an official Seattle document.
### Sort and keep all unique rows
Once all rows are sorted, they are checked for uniqueness. Any duplicate rows are deleted, as well as any rows differing by only one column.
If a row differs by one column, all rows detected are deleted. The loss is minimal, and it logs to STDOUT which rows are removed.
Rows are compared on latitude and longitude as well as the preserved columns, so different listings that happen to share a neighbourhood group, room type, price and minimum nights aren't mistaken for duplicates.
### Ingestion
Once the CSV file is processed, the data can be directly ingested into a database. This has been tested, showing zero errors so far.

## Training  
### Load cleaned data from cleaning step
Each run of `train.py` trains one model. The training process loads from a pre-cleaned file to avoid duplicating work shared between models.  
### Training options
`train.py` takes command-line options that change how the model is trained. Run with no options, it trains the default model, which is how `harness.py` runs it.

| Option | Default | Effect |
| :--- | :--- | :--- |
| `--predictors` | `neighbourhood_group room_type minimum_nights number_of_reviews` | Columns used to predict price |
| `--room-type-baseline` | `"Entire home/apt"` | Room type the other room types are compared against. Ignored when room type isn't a predictor |
| `--neighbourhood-group-baseline` | `"Ballard"` | Neighbourhood group the other neighbourhood groups are compared against. Ignored when neighbourhood group isn't a predictor |
| `--log-price` / `--no-log-price` | `--log-price` | Fit log(price), or with `--no-log-price` fit price itself |
| `--seed` | `437` | Random seed for the train/test split |

A baseline must be spelled exactly as in the data. Note that the column is `neighbourhood_group`, but one of its values is `"Other neighborhoods"`. If a baseline doesn't match, `train.py` lists the values it accepts.

For example:
```
python train.py --predictors room_type minimum_nights number_of_reviews --no-log-price
python train.py --neighbourhood-group-baseline "Capitol Hill"
```
### Separate target from predictors  
The model targets price based on the predictor columns chosen with `--predictors`. By default these are all the other preserved columns.  
### Partition training and test data  
80% of the data is for training and 20% is for testing, and the split is partitioned on room type and neighbourhood group together. This split was chosen such that the rarest room types and neighbourhood groups are guaranteed to have at least 2 elements in the test set, as the rarest room type (shared room) has only 10 entries in the clean dataset, and the rarest neighbourhood group (Interbay) only 11. A combination of room type and neighbourhood group with fewer than 5 listings is too small to partition on its own, so it's partitioned with the rest of its room type instead. This only happens to shared rooms, whose 10 listings are spread over four neighbourhood groups. Which listings land in each set depends on `--seed`: the same seed always gives the same split.
### Enumerate room type and neighbourhood group  
When room type or neighbourhood group is a predictor, each of its values except the baseline is trained as a 0/1 indicator. The coefficients on them are the price adjustments for that room type or neighbourhood group compared to the baseline. The baselines are Entire home/apt and Ballard unless `--room-type-baseline` or `--neighbourhood-group-baseline` names another. Changing a baseline only changes what the coefficients are measured against, not the predictions: the training sweep gets identical scores for every baseline.  
### Fit price or log(price)
By default the model fits log(price), so each predictor changes the price by a percentage rather than by a fixed dollar amount. Its predictions are converted back with exp, so it still predicts prices in dollars. This is the default because it gives the lowest MAE in the training sweep below. With `--no-log-price` it fits price directly instead.
### Train and score  
The model is trained and scored on the test set, and three metrics are printed to the console: R2 (the share of price variation explained), and RMSE and MAE (typical error in dollars, with RMSE punishing big misses more). The training sweep below uses these metrics to compare training options.  
### Save the model to a file
The model is then saved to a file for the harness to utilize, to avoid retraining the model for each interactive prediction made by the user. Every run of `train.py` overwrites this file, so running it with options replaces the model `harness.py` uses. Run `python train.py` with no options to restore the default model.

## Training sweep
`training_sweep.py` trains a model with every combination of the training options and ranks them, to find which options give the best model. Run it with `python training_sweep.py`.
### Configurations
- Every combination of the four predictor columns (15 in all)
- When room type is a predictor, each of the 4 room types as its baseline
- When neighbourhood group is a predictor, each of the 17 neighbourhood groups as its baseline
- When both are predictors, every pairing of those baselines (68 in all)
- Each of those fit on both price and log(price)

That gives 718 configurations.
### Average over several splits
Each configuration is trained on 5 different train/test splits (seeds 0 to 4), and its metrics are averaged, so the ranking doesn't depend on which listings happen to land in one test set. The 3590 runs happen in parallel, each in its own temporary folder, so the sweep never overwrites the saved model.
### Rank
Each metric is ranked separately, with 1 as the best: higher R2 is better, and lower RMSE and MAE are better. Tied scores share the better rank. Configurations are ordered by the average of their three ranks and written to `data/training_sweep_results.csv`.
### Results
The top four, listing each predictor set and fit once. The results file lists each one once per choice of baselines, all with the same scores, since a baseline doesn't change predictions.

| Predictors | Fit | R2 | RMSE | MAE | Average rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| all four | price | 0.0599 | $232.60 | $100.02 | 102.67 (best) |
| all four (the default model) | log(price) | 0.0475 | $234.53 | $91.53 | 142.33 |
| neighbourhood_group, room_type, number_of_reviews | price | 0.0567 | $232.83 | $101.10 | 176.67 |
| room_type, minimum_nights, number_of_reviews | price | 0.0554 | $233.10 | $101.47 | 273.00 |

- The default model uses all four predictors and fits log(price), because that gives the lowest MAE of any configuration. Fitting price instead ranks best overall, with the highest R2 and lowest RMSE.
- Neighbourhood group helps a little: adding it to the other three predictors raises R2 from 0.0554 to 0.0599 and lowers MAE by about $1.45. On its own it explains almost none of the variation in price (R2 0.0053).
- Fitting log(price) gives the lowest MAE, but a lower R2 and higher RMSE: it is closer on most listings, but misses by more on some.
- Room type matters most. Every configuration that uses it ranks above every configuration that doesn't.
- Even the best configuration explains only about 6% of the variation in price, so these columns alone predict price poorly.