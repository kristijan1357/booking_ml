# Booking Cancellation Prediction

End-to-end machine learning system predicting whether a hotel booking will be cancelled, from a reproducible training pipeline through to containerised batch inference writing predictions back to a production database.

The point of this project was not the model. CatBoost on tabular booking data is a solved problem. The work was making the whole thing reproducible: every stage versioned, every parameter tracked, and the trained model deployable without a human copying files around.

## Architecture

```
                 ┌─────────────────────────────────────┐
  raw bookings → │  DVC pipeline (5 stages)            │ → model.joblib
     (CSV/DB)    │  select → featurize → split →       │    scores.json
                 │  train → evaluate                   │
                 └─────────────────────────────────────┘
                                   │
                                   ▼  S3
                 ┌─────────────────────────────────────┐
  Postgres    ←→ │  Batch inference container          │
  (bookings,     │  AWS Lambda / ECR                   │
   predictions)  │  cursor-paged, writes predictions   │
                 └─────────────────────────────────────┘
```

## Training pipeline

Five DVC stages, each with declared dependencies, parameters and outputs, so `dvc repro` reruns only what changed and `dvc.lock` records exactly which data produced which model.

| Stage | Input | Output |
|---|---|---|
| `data_selection` | Raw bookings | Bookings filtered by creation window, check-in cutoff and property |
| `featurize` | Filtered bookings | Feature matrix, booking IDs, referrer encoding |
| `train-test-split` | Features | Train/test splits with IDs preserved |
| `train` | Splits | Trained CatBoost model |
| `evaluate` | Model, test set | `scores.json`, per-booking predictions |

All tunables live in `params.yaml` rather than in code: the data window, test size and random seed, and CatBoost's iterations, learning rate, early stopping and ignored features. Changing a parameter and rerunning gives a new entry in `dvc.lock` with its own metrics.

### Features

Raw booking records carry little predictive signal on their own, so most of the work is derived from the date fields:

- **`notice_period`** — days between booking creation and check-in. The strongest single signal in this kind of data: bookings made far in advance cancel more.
- **`nights`** — length of stay
- **`weekdays`** — number of weekend nights in the stay, computed by walking the date range
- **`day_of_creation`, `month_of_creation`, `day_of_checkin`, `month_of_checkin`** — seasonality and day-of-week effects
- Plus `num_adult`, `num_child`, `price`, `rooms_booked`, `room_id`, `currency` and `referer`

Referrer is label-encoded through a dictionary persisted alongside the model, so inference decodes to the same categories the model was trained on. Seven features are declared categorical and handled natively by CatBoost rather than one-hot encoded.

### Evaluation

`evaluate.py` reports more than accuracy, which matters because cancellation is the minority class:

- Accuracy and the full confusion matrix
- ROC AUC and average precision
- The precision-recall curve and ROC curve across thresholds
- **Optimal decision threshold** chosen two ways: maximising Youden's J (`tpr - fpr`), and maximising F-score

That last part is the piece most tutorials skip. The default 0.5 threshold is rarely the right operating point when classes are imbalanced and the two error types cost different amounts, so the threshold is selected from the curve rather than assumed.

## Results

Held-out test set:

| Metric | Value |
|---|---|
| Accuracy | 0.9080 |
| ROC AUC | 0.8946 |
| F1 at optimal threshold | 0.8377 |
| Optimal threshold | 0.5982 |

An AUC of 0.89 means the model genuinely ranks bookings by cancellation risk rather than leaning on the majority class, which 90.8% accuracy alone would not establish. The gap between accuracy and F1 is the imbalance showing through, and it is the reason both are reported.

The more useful result is the threshold. Selecting the operating point from the ROC curve gives 0.598 rather than the default 0.5, so a booking needs noticeably more evidence before the model commits. Deploying at 0.5 would have shifted the error balance without anyone noticing, which is exactly the kind of silent miscalibration that threshold selection exists to catch.

«Optional: paste the confusion matrix from scores.json and add a sentence on which error type dominates.»

## Inference service

A separate container (`predict_bookings/`) runs batch prediction against a Postgres database:

- Loads the packaged model from **S3** at startup, or from a mounted path for local runs
- Pages through bookings with a **server-side cursor** in configurable batches, so memory stays flat regardless of table size
- Handles two modes: scoring **new** bookings, and **re-scoring modified** ones through a temporary table and an update join
- Writes cancellation probabilities back to the database
- Packaged for **AWS Lambda** via ECR

`docker-compose.yml` brings up Postgres with the schema initialised and the prediction service alongside it, so the whole thing runs locally without AWS.

## Interpretability

`show_feature_importance` computes SHAP values over the test pool, so predictions can be explained per booking rather than only in aggregate. This matters for a system whose output feeds commercial decisions: a revenue manager asking why a particular booking was flagged needs an answer.

## Running it

### Training

```bash
cd scripts
dvc repro                 # run the full pipeline
dvc metrics show          # see scores.json
dvc params diff           # compare parameter sets between runs
```

Or in Docker:

```bash
docker build -t booking-ml:latest .
docker run -v "$PWD/data:/data" -v "$PWD/models:/models" -it booking-ml train_model.py
```

### Inference, locally

```bash
cd predict_bookings
cp variables.env.default variables.env     # then fill in
docker-compose up
```

### Notebook

```bash
docker run --entrypoint jupyter -it -p 8888:8888 \
  -v "$PWD/notebooks:/app/notebooks" -v "$PWD/models:/app/models" \
  booking-ml notebook --ip 0.0.0.0 --allow-root --no-browser
```

## Repository

```
scripts/              DVC pipeline: data selection, featurization, split, train, evaluate
  dvc.yaml            Stage definitions
  params.yaml         All tunable parameters
  feature_selection.py  Date-derived feature engineering
  s3.py, deploy.py    Model packaging and upload
predict_bookings/     Batch inference service
  predict.py          Cursor-paged scoring loop
  db/                 Postgres communication
  init_db/            Schema
  Dockerfile          Lambda-compatible image
notebooks/            Model review and analysis
sql-scripts/          Database schema for the ML tables
```

## Limitations

- Random train/test split rather than a temporal one. Bookings are time-ordered and cancellation behaviour shifts with season and market conditions, so a random split likely overstates performance on future bookings.
- The data window ends before March 2020, so the model has never seen pandemic-era cancellation behaviour.
- Single split with no cross-validation, so small differences between parameter sets are not meaningful.
- `status` is collapsed to binary with everything other than 0 treated as confirmed, which merges several real states.
- No monitoring of prediction drift once deployed.

## Stack

Python, CatBoost, scikit-learn, pandas, SHAP, DVC, Docker, docker-compose, PostgreSQL, AWS (S3, ECR, Lambda), Jupyter.
