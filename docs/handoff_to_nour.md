# Handoff to Nour: model for deployment

From Aysha. Everything below comes from the notebooks and outputs in the repo. You do not need to retrain or re-evaluate anything.

## 1. The model

| Item | Value |
|---|---|
| Model | scikit-learn `RandomForestRegressor`, saved with MLflow (pickle, `model.pkl`, 34,799,055 bytes) |
| MLflow experiment ID | `2825461051145532` (notebook `06_train_random_forest`) |
| Training run ID | `b80c285cc4ea42febd3ef8e5cc88e1a0` (run name `rf_v1_first_model`) |
| Logged model ID | `m-acf95ca40bf34137878254f901870a15` |
| Code commit | [Aysha: paste the commit SHA of the commit that contains `notebooks/06_train_random_forest.py`] |
| Parameters | `n_estimators=100`, `max_depth=12`, `min_samples_leaf=50`, `max_features=1.0`, `random_state=42` |
| Training loss | Squared error (the default). The model is judged by MAE. |

**Getting the files.** The model folder has five files: `MLmodel`, `model.pkl`, `requirements.txt`, `conda.yaml`, `python_env.yaml`. They are stored in the MLflow run above (Databricks, run page, Artifacts tab, `model` folder). `model.pkl` is 35 MB, so it is not in Git. Aysha will send you the five files; if you can open the run, you can also download them yourself. In Azure ML, register that folder as the model.

**Environment (must match).** Python 3.12.3, scikit-learn 1.6.1, pandas 2.2.3, mlflow 3.8.1, cloudpickle 3.0.0, psutil 5.9.0 (see the model's `requirements.txt`). The pickle was written with scikit-learn 1.6.1, so keep that version. If the Azure ML image uses a different Python or scikit-learn, tell Aysha before changing it: loading may fail or change results, and the model can be re-exported.

## 2. Data and feature versions (for registration)

| Item | Value |
|---|---|
| Frozen feature data | `abfss://curated@bookrating60308393.dfs.core.windows.net/goodreads/v1/features_frozen_v1/` (manifest: `manifests/features_frozen_v1.json`) |
| Frozen tables | `dsai3202_databricks.proj_bookrating.features_{train,validation,test}_v1_frozen` |
| Training sample | 2,090,485 rows, chosen by `xxhash64(user_id, book_id, 'sample-v1') % 1000 < 25` on the frozen train split |
| Validation sample | 1,043,908 rows, same rule with cutoff 100 (used only to choose settings) |
| Seed | 42 |
| Features (this exact order) | `reader_avg_rating`, `reader_rating_count`, `book_avg_rating`, `book_rating_count` |

## 3. Metrics (for registration)

Evaluated once on the full untouched test split (10,455,821 rows), model chosen on validation beforehand. Full JSON: `model_results/test_results_v1.json` in the curated container.

| Predictor | Test MAE | Test RMSE |
|---|---:|---:|
| **Random Forest (this model)** | **0.6609** | **0.8481** |
| Book-average baseline | 0.7550 | 0.9475 |
| Reader-average (reference) | 0.6925 | 0.8857 |
| Global mean (reference) | 0.7637 | 0.9859 |

MAE improvement over the book-average baseline: 0.0941 per rating (95% CI 0.0938 to 0.0943), a 12.46% reduction.

**Limitations to record with the model**
- Trained on a 2.5% random sample of the training rows, with squared-error loss.
- The split is random per reader-book pair, not time-based, so it does not measure performance on future ratings or on brand-new readers.
- It is worse than the baseline on true 4-star ratings (MAE 0.3353 against 0.2417) and compresses predictions toward the middle, so 1-star ratings have large errors (MAE 2.41).
- It appears to rely mostly on the reader's average rating.
- The features are only averages and counts, so it cannot anticipate a reader who suddenly rates against their usual pattern.

## 4. Input contract (proposal; adjust if you need to, and document the final version)

The endpoint accepts **computed features, not raw records**. A caller sends the four features per row.

Request:

```json
{
  "inputs": [
    {
      "row_id": "r01",
      "reader_avg_rating": 3.7341772151898733,
      "reader_rating_count": 79,
      "book_avg_rating": 3.8767890479153704,
      "book_rating_count": 3214
    }
  ]
}
```

Response:

```json
{
  "model_version": "<registered model name and version>",
  "predictions": [
    {"row_id": "r01", "predicted_rating": 3.704857192378488}
  ]
}
```

| Field | Type | Valid values |
|---|---|---|
| `row_id` | string, optional | Echoed back so predictions can be matched to inputs |
| `reader_avg_rating` | number | 1.0 to 5.0 |
| `reader_rating_count` | number | whole number, 0 or more |
| `book_avg_rating` | number | 1.0 to 5.0 |
| `book_rating_count` | number | whole number, 0 or more |

All four numeric fields are required. The model's signature types them as doubles, so convert to float64 before predicting.

**Error behavior (put validation in the scoring script).** Return HTTP 400 with a clear message for: a missing field, a non-numeric value, an average outside 1 to 5, a negative or non-whole count, an empty `inputs` list. Do not let the model run on invalid rows.

Output: one decimal rating per input row, in the same order as the inputs.

## 5. How a caller gets the four features

The training aggregates are saved so a caller can compute the features for any reader and book.

| Item | Location |
|---|---|
| Reader table | `dsai3202_databricks.proj_bookrating.reader_train_agg_v1` (`user_id`, `reader_sum`, `reader_cnt`), folder `feature_lookup_v1/reader/` |
| Book table | `dsai3202_databricks.proj_bookrating.book_train_agg_v1` (`book_id`, `book_sum`, `book_cnt`), folder `feature_lookup_v1/book/` |
| Manifest | `feature_lookup_v1/_manifest.json`: 83,638,178 training rows, 810,240 readers, 2,205,361 books, global mean `3.939455221035542` |

Rule (the same one used for validation and test rows):

- `reader_rating_count = reader_cnt` (0 if the reader is not in the table)
- `reader_avg_rating = reader_sum / reader_cnt`, or the global mean `3.939455221035542` when the count is 0
- the book features are computed the same way from `book_sum` and `book_cnt`

All of this is under `abfss://curated@bookrating60308393.dfs.core.windows.net/goodreads/v1/`. The lookup was checked: it reproduces the features of all 20 fixed inputs with zero difference.

## 6. Fixed inputs for the consistency check

`handoff/fixed_inputs_v1.csv` has 20 rows with `row_id`, `user_id`, `book_id`, the four features, and `expected_prediction` from the saved model. They include typical rows, books with 2 to 4 ratings (r11, r13, r14, r17), unseen books (r12, r15, r16) and unseen readers (r18, r19, r20).

- Send the four feature columns to the endpoint and match each response to its row by `row_id`.
- Suggested tolerance: **absolute difference of at most 1e-6**. The model downloaded from MLflow reproduces its saved test predictions to 1.33e-15, so any larger gap comes from the deployment or from rounding in the response.
- Save the inputs, the deployed outputs, the model version, the largest absolute difference and a pass/fail line.

## 7. What I need back from you

GitHub commit link, registered model name and version, endpoint and deployment names, an example request, your test evidence, the latency result, and the cleanup and redeployment steps, as in the plan. Keep endpoint keys and tokens out of GitHub.
