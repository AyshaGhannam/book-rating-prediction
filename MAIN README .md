# Book Rating Prediction

**Course:** DSAI3202 Fall 2026, Project Phases 1 and 2
**Team:** Aysha Ghannam (60308393) and Nour Ben Ayed (60305269)

**Where things are:** Phase 1 (data pipeline and features) is sections 1-5. Phase 2 (model, validation, deployment) is sections 6-8. AI use is section 9.

---

## 1. Project and hypothesis

- **Problem:** predict the 1-5 star rating a reader would give a book.
- **Target:** `rating`, an explicit whole-star rating from 1 to 5.
- **Baseline plan:** predict the book's average training rating. For books unseen in training, predict the overall training average.
- **Hypothesis:** a Random Forest using reader and book rating histories will achieve a lower test mean absolute error (MAE) than the baseline.
- **Approved refinements:** none.
- **Scope:** Phase 1 built and validated the data pipeline and features (sections 2-5). Phase 2 trains, validates, registers and deploys the model (sections 6-8).
- **Hypothesis outcome (Phase 2):** supported. On the untouched test split the Random Forest reached MAE 0.6609 against 0.7550 for the book-average baseline (section 6). The model is deployed as an Azure ML managed online endpoint (section 7).

The dataset is Goodreads (UCSD Book Graph).

---

## 2. Dataset and architecture

### Source and ingestion

| Item | Detail |
|---|---|
| Dataset | Goodreads interactions, UCSD Book Graph |
| Source link | https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_interactions.csv |
| Format and size | CSV, 4,318,621,741 bytes (4.319 GB, shown as 4.02 GiB in Azure) |
| Version | `v1` |
| Raw schema | `user_id`, `book_id`, `is_read`, `rating`, `is_reviewed` |
| Ingestion mode | Batch: download once, upload to the Azure raw container |
| Refresh strategy | Fixed snapshot. A new release would go to a new versioned path (for example `v2`); `v1` is never overwritten. |
| Manifest | [`manifests/manifest_v1.json`](manifests/manifest_v1.json) |
| SHA-256 | `A204BCD79E3DEC594B3D8DA6CBFF68598D121C087FF38E7A05589C019EC830EB` (the original and the copy downloaded back from Azure matched) |

**Repeat ingestion.** [`notebooks/04_verify_ingestion_rerun.py`](notebooks/04_verify_ingestion_rerun.py) finds exactly one raw file, checks its size against the manifest, skips the upload, and asserts that path, size and modification time are unchanged. Output: [`evidence/ingestion_rerun.txt`](evidence/ingestion_rerun.txt).

A rating of 0 means the reader gave no explicit rating, so those rows are excluded from the prediction dataset.

### Storage layout

| Layer | Location (storage account `bookrating60308393`) | Contents |
|---|---|---|
| Raw | `raw` container, `goodreads/v1/goodreads_interactions.csv` | Original CSV, never modified |
| Processed | `processed` container, `goodreads/v1/_staging/ratings_a539f0c69fe247f690d2860544c8a9c0/` | Cleaned ratings, 33 Snappy Parquet files |
| Reports | `processed` container, `goodreads/v1/run_reports/` | One JSON cleaning report per run |
| Curated | `curated` container, `goodreads/v1/features/{train,validation,test}/` | Feature outputs (Phase 1) |
| Curated (Phase 2) | `curated` container, `goodreads/v1/features_frozen_v1/` | Frozen copy of the feature outputs used for modeling |
| Curated (Phase 2) | `curated` container, `goodreads/v1/model_results/` | Baseline results, test results and test predictions |
| Curated (Phase 2) | `curated` container, `goodreads/v1/feature_lookup_v1/` | Training aggregates per reader and per book, for computing features at prediction time |
| Curated (Phase 2) | `curated` container, `goodreads/v1/handoff/fixed_inputs_v1.csv` | Fixed example inputs with expected predictions |

### Architecture

```mermaid
flowchart LR
    A["Goodreads CSV"] -->|"upload with rerun guard"| B[("ADLS Gen2: raw")]
    B --> C["Databricks job task: clean"]
    C --> D[("ADLS Gen2: processed Parquet")]
    D --> E["Unity Catalog: bookrating_ratings_v1"]
    E --> F["Databricks job task: features"]
    F --> G[("ADLS Gen2: curated")]
    G --> H["Unity Catalog: features_train, features_validation, features_test"]
    E --> I["EDA notebook"]
```

| Azure service | Role |
|---|---|
| Azure Data Lake Storage Gen2 | Raw, processed and curated storage |
| Azure Databricks | Compute for cleaning, features, EDA, and (Phase 2) model training and evaluation; the job `proj-bookrating-phase1` runs `clean` then `features` |
| Unity Catalog | Catalog of the cleaned table and the feature tables |
| MLflow (in Databricks) | Phase 2: tracks training runs, parameters, metrics and the logged model |
| Azure Machine Learning | Phase 2: model registration and the managed online endpoint `bookrating-endpoint` (section 7) |

The Phase 2 flow is shown in section 7.

### Catalog and lineage

**Lineage:** raw CSV -> processed Parquet -> `bookrating_ratings_v1` -> `features_train`, `features_validation`, `features_test` -> (Phase 2) frozen copy `features_frozen_v1` -> model -> registered model -> endpoint.

**Cleaned table:** `dsai3202_databricks.proj_bookrating.bookrating_ratings_v1`, one row per reader-book pair. Table and column descriptions are saved in Unity Catalog by notebook 01.

| Column | Type | Description |
|---|---|---|
| `user_id` | bigint | Reader ID; with `book_id`, the logical unique key |
| `book_id` | bigint | Book ID; with `user_id`, the logical unique key |
| `is_read` | int | Source read indicator, 0 or 1; kept for reference |
| `rating` | int | Explicit rating 1-5; the prediction target |
| `is_reviewed` | int | Source review indicator, 0 or 1; kept for reference |

The key is logical, not enforced by the table; uniqueness is checked on every run.

---

## 3. Run the pipeline

### Prerequisites

- Access to the `dsai3202-databricks` workspace and to the `dsai3202_databricks.proj_bookrating` schema.
- A cluster on Databricks Runtime 18 LTS (the Phase 1 job used two workers, 4 cores and 16 GB each). Everything used (PySpark, Spark SQL) comes with the runtime, so there is no separate dependency file. Phase 2 package versions are listed in section 6.
- Read and write access to storage account `bookrating60308393` (containers `raw`, `processed`, `curated`).
- The raw CSV uploaded to `raw/goodreads/v1/`. To set up from scratch: create the three containers, download the CSV from the source link, upload it, and compare its SHA-256 with the manifest.
- For the Phase 2 deployment: an Azure ML workspace, the Azure CLI with the `ml` extension, and permission to register models and create online endpoints (section 7).

### Files

| File | Purpose |
|---|---|
| [`notebooks/01_clean_goodreads (1).py`](notebooks/01_clean_goodreads%20%281%29.py) | Validate, clean, publish and register the ratings |
| [`notebooks/02_prepare_features.py`](notebooks/02_prepare_features.py) | Splits, features, validation, publication |
| [`notebooks/03_eda_goodreads.py`](notebooks/03_eda_goodreads.py) | Exploratory analysis and storage sizes |
| [`notebooks/04_verify_ingestion_rerun.py`](notebooks/04_verify_ingestion_rerun.py) | Raw-file rerun check |
| [`notebooks/05_freeze_and_baseline.py`](notebooks/05_freeze_and_baseline.py) | Phase 2: freeze the features and compute validation baselines |
| [`notebooks/06_train_random_forest.py`](notebooks/06_train_random_forest.py) | Phase 2: sampling, training, tuning, test evaluation, error analysis, handoff checks |
| [`jobs/proj-booking-phase1.json`](jobs/proj-booking-phase1.json) | Exported job configuration for `proj-bookrating-phase1` |
| [`tests/fixture_missing_rating.csv`](tests/fixture_missing_rating.csv) | Test input without the `rating` column |
| [`manifests/features_frozen_v1.json`](manifests/features_frozen_v1.json) | Phase 2: manifest of the frozen feature data |
| [`handoff/fixed_inputs_v1.csv`](handoff/fixed_inputs_v1.csv) | Phase 2: 20 fixed inputs with expected predictions |
| [`docs/handoff_to_nour.md`](docs/handoff_to_nour.md) | Phase 2: handoff note from modeling to deployment |
| [`deployment/score.py`](deployment/score.py) | Phase 2: scoring script; checks the input and returns predictions |
| [`deployment/deploy.yml`](deployment/deploy.yml), [`deployment/conda.yaml`](deployment/conda.yaml) | Phase 2: deployment and environment settings |
| [`deployment/MLmodel`](deployment/MLmodel) | Phase 2: model description from MLflow |
| [`deployment/test_consistency.py`](deployment/test_consistency.py) | Phase 2: compares deployed and offline predictions |
| [`deployment/test_invalid_and_performance.py`](deployment/test_invalid_and_performance.py) | Phase 2: bad requests and latency test |

### Run the automated job (Phase 1)

1. Import the notebooks into the workspace. Create the job from the exported JSON (Jobs & Pipelines, create from JSON) and set the notebook paths and `existing_cluster_id` to your workspace and cluster.
2. Start the cluster, open the job `proj-bookrating-phase1` and click **Run now**. Keep the default `input_path` (the raw `v1` CSV). The `features` task runs only after `clean` succeeds.
3. Check the published counts:

```sql
REFRESH TABLE dsai3202_databricks.proj_bookrating.features_train;
REFRESH TABLE dsai3202_databricks.proj_bookrating.features_validation;
REFRESH TABLE dsai3202_databricks.proj_bookrating.features_test;

SELECT 'train' AS split, COUNT(*) AS n FROM dsai3202_databricks.proj_bookrating.features_train
UNION ALL SELECT 'validation', COUNT(*) FROM dsai3202_databricks.proj_bookrating.features_validation
UNION ALL SELECT 'test', COUNT(*) FROM dsai3202_databricks.proj_bookrating.features_test;
```

Expected: 83,638,178 (train), 10,457,550 (validation), 10,455,821 (test).

### Run the notebooks manually

Run `01_clean_goodreads` first, then `02_prepare_features` or `03_eda_goodreads` (EDA does not need the feature tables). `04_verify_ingestion_rerun` can be run at any time. See also [`notebooks/README.md`](notebooks/README.md).

For Phase 2, run `05_freeze_and_baseline`, then `06_train_random_forest` (see "How to run Phase 2" in section 6). To deploy and test the model, see section 7.

### Controlled failure test

Run the job once with `input_path` overridden to the full Azure path of a separate copy of `tests/fixture_missing_rating.csv`. Use the default `input_path` again for normal runs.

---

## 4. Results and features

### Row accounting

| Measure | Result |
|---|---:|
| Raw interactions | 228,648,342 |
| Unrated interactions excluded (rating 0) | 124,096,793 |
| Explicit ratings saved | 104,551,549 |
| Invalid field values | 0 |
| Repeated reader-book pairs | 0 |

228,648,342 - 124,096,793 = 104,551,549. The only excluded rows are the unrated ones. A cleaning report for each run is saved to `processed/goodreads/v1/run_reports/`.

### Quality rules

Order: read raw -> check columns -> convert types with `try_cast` (bad values become null and are counted as invalid) -> check values -> check duplicates -> filter to ratings 1-5 -> write Parquet -> verify -> register table -> write report.

Publication stops (the notebook raises an error) if:

- the columns are not exactly `user_id`, `book_id`, `is_read`, `rating`, `is_reviewed`;
- any `user_id` or `book_id` is null or negative, any `rating` is null or outside 0-5, or `is_read` or `is_reviewed` is not 0 or 1;
- any reader-book pair is repeated, or there are no explicit ratings;
- input rows do not equal explicit plus unrated rows;
- the saved row count or column types differ from the expected ones, or the table already points to a different output.

For features, `02_prepare_features` writes to a staging folder and publishes only if there are no missing, non-finite or out-of-range feature values (averages 1-5, counts at least 0), no lost or duplicated rows, and split counts match. A failure leaves the previous published outputs in place.

### Runs

Job `proj-bookrating-phase1` (ID `741628860534238`)

| Test | Run ID | Duration | Result |
|---|---|---|---|
| Successful run | `692763854509075` | 9m 35s | Both tasks succeeded |
| Rerun | `79041621458263` | 9m 30s | Succeeded; counts matched, no duplicate rows |
| Controlled failure (no `rating` column) | `993624055488619` | 26s | `clean` rejected the input; `features` skipped; published tables unchanged |
| Normal run after failure | `34636616976155` | 9m 34s | Succeeded with the expected counts |

Other checks: the cleaning rerun reused the published data and report (still 104,551,549 rows, same column types), and notebook 01 also tests a missing-`rating` input and confirms the published files are unchanged.

### Splits

`02_prepare_features` hashes `user_id` and `book_id` into 100 buckets: 0-79 train, 80-89 validation, 90-99 test. The same pair always lands in the same split. No sampling is used anywhere in Phase 1.

| Split | Rows |
|---|---:|
| Train | 83,638,178 |
| Validation | 10,457,550 |
| Test | 10,455,821 |
| **Total** | **104,551,549** |

No pair appears in more than one split.

### Output paths

Feature outputs are in `abfss://curated@bookrating60308393.dfs.core.windows.net/goodreads/v1/features/` under `train/`, `validation/` and `test/`, registered as `features_train`, `features_validation` and `features_test`. A rerun replaces these folders instead of appending, which is why Phase 2 freezes a copy (section 6).

### Exploratory analysis

EDA ([`notebooks/03_eda_goodreads.py`](notebooks/03_eda_goodreads.py)) ran on the **full** cleaned dataset, not a sample.

| Finding | Value |
|---|---|
| Ratings, readers, books | 104,551,549; 816,371; 2,325,541 |
| Mean rating | 3.939 |
| Share of 4 and 5 star ratings | 69.83% |
| Median ratings per reader / per book | 55 / 4 |
| Books / readers with fewer than 5 ratings | 51.34% / 8.09% |
| Correlation of `log(1 + book rating count)` with average book rating | 0.0219 |

**Risks and what they mean for modeling.**

- Ratings are skewed high, so a constant near 4 is already a strong baseline. The model must be judged against the baseline MAE.
- Activity is very uneven: the median book has 4 ratings. Averages from short histories are unstable, so every average is paired with a count.
- Many validation and test rows will involve books or readers with little or no training history, so the features define a fallback for unseen history.
- Popularity (rating count) shows little linear relation to average rating, so counts are kept as separate features.

### Features

All features come from the training split of `bookrating_ratings_v1`.

| Feature | Type | Definition | Available at prediction time |
|---|---|---|---|
| `reader_avg_rating` | double | Average of the reader's eligible training ratings | Yes, from stored training aggregates (section 7) |
| `reader_rating_count` | long | Number of those ratings | Yes |
| `book_avg_rating` | double | Average of the book's eligible training ratings | Yes |
| `book_rating_count` | long | Number of those ratings | Yes |

The feature tables also keep `user_id`, `book_id`, `rating` (target) and `split`. No feature selection was used.

**Fallbacks.** With `S` the sum and `N` the number of training ratings: for a training row, the row's own rating is removed from its reader and book sums and counts; if no history remains the count is 0 and the average is `(S - rating) / (N - 1)`. Validation and test rows use the full training aggregates; with no history the average is `S / N` and the count is 0. Prediction uses the same rule.

**Leakage risks and mitigations.**

| Risk | Mitigation |
|---|---|
| A training row's rating is inside its own averages | Removed from its features; tested on a small hand-checked example in notebook 02 |
| Validation or test ratings influence features | Aggregates come from training rows only |
| The same pair appears in two splits | Deterministic hash split, checked: no overlap |
| The fallback average includes the row's own rating | The training fallback subtracts the row's rating |
| Unseen readers and books | Count is 0 with the training mean, so the model can recognize them |

**Limitation.** The hash split is random, not time-based, so it does not measure performance on future ratings.

Phase 2 uses these features unchanged. See section 6.

---

## 5. Resource use and contributions (Phase 1)

### Justified choice: Snappy Parquet instead of CSV

Cleaned ratings are stored as Snappy Parquet. The raw CSV is 4.319 GB and the cleaned output is 0.490 GB in 33 files (88.65% smaller). This compares different row sets and formats, so it reflects both dropping 124,096,793 unrated rows and the columnar format, not compression alone. The smaller, columnar table is what cleaning, EDA and features read. The whole job takes about 9.5 minutes on two 4-core, 16 GB workers (about 6.5 minutes cleaning, 3 minutes features). Validating staged features before publishing adds time to each run; it is kept because the failed run showed it protects the published tables.

### Cleanup

Stop the lab cluster when neither teammate is using it. Keep the raw snapshot, published outputs and run evidence.

### Contributions

#### Aysha Ghannam: ingestion, cleaning and EDA

| Area | Work | Files |
|---|---|---|
| Storage and ingestion | Set up storage account `bookrating60308393` with `raw`, `processed` and `curated` containers. Downloaded the Goodreads CSV, uploaded it to `raw/goodreads/v1/`, and verified the upload by comparing the SHA-256 of the original file with a copy downloaded back from Azure. | [`manifests/manifest_v1.json`](manifests/manifest_v1.json) |
| Rerun guard | Checked that repeating ingestion finds exactly one raw file, skips the upload, and leaves its path, size and modification time unchanged. | [`notebooks/04_verify_ingestion_rerun.py`](notebooks/04_verify_ingestion_rerun.py) |
| Cleaning and validation | Checked the column names, converted types safely with `try_cast`, and checked IDs, ratings and the 0/1 indicator fields. Checked repeated reader-book pairs, excluded the 124,096,793 unrated rows, and reconciled the row counts (228,648,342 input, 104,551,549 saved). Defined the checks that stop publication. | [`notebooks/01_clean_goodreads (1).py`](notebooks/01_clean_goodreads%20%281%29.py) |
| Publication and catalog | Wrote the cleaned ratings as Snappy Parquet, verified the saved row count and column types, registered `bookrating_ratings_v1` in Unity Catalog, added table and column descriptions, and saved a JSON cleaning report for each run. | Same notebook |
| Failure test | Added a missing-`rating` test inside the notebook. Added the `input_path` widget, which the job uses for the controlled failure run. | Same notebook |
| EDA and measurements | Analysed rating distribution, reader and book activity, short-history shares, and the correlation between book rating count and average rating on the full cleaned dataset. Measured the raw CSV against the cleaned Parquet size (4.319 GB to 0.490 GB, 88.65% smaller). | [`notebooks/03_eda_goodreads.py`](notebooks/03_eda_goodreads.py) |
| Documentation | Combined both members' work into the README. | `README.md` |

#### Nour Ben Ayed: splits, features and automation

| Area | Work | Files |
|---|---|---|
| Reproducible splits | Built the hash split of `user_id` and `book_id` into 100 buckets (0-79 train, 80-89 validation, 90-99 test). Checked that the split counts add up to 104,551,549 and that no reader-book pair appears in more than one split. | [`notebooks/02_prepare_features.py`](notebooks/02_prepare_features.py) |
| Features | Built `reader_avg_rating`, `reader_rating_count`, `book_avg_rating` and `book_rating_count` from training ratings only. Removed each training row's own rating from its features, and defined the fallback for readers and books with no history. | Same notebook |
| Leakage test | Tested target exclusion and the fallbacks on a small hand-checked table with known answers before running on the full data. | Same notebook |
| Validation and publication | Wrote features to a staging folder and checked them for missing or non-finite values, averages outside 1-5, negative counts, and lost or duplicated rows. Published only if all checks passed, replaced the old folders so reruns don't add duplicates, and registered `features_train`, `features_validation` and `features_test`. | Same notebook |
| Automated job | Configured the Databricks job `proj-bookrating-phase1` with `features` depending on `clean`, and exported its configuration. | [`jobs/proj-booking-phase1.json`](jobs/proj-booking-phase1.json) |
| Job tests | Ran the job four times: success, rerun, controlled failure and recovery. Created the test input without the `rating` column and used it with the `input_path` override. The failed run stopped at `clean` in 26 seconds, skipped `features` and left the published tables unchanged. | [`tests/fixture_missing_rating.csv`](tests/fixture_missing_rating.csv) |

#### Shared

Both members reviewed each other's outputs: the cleaned table feeds the feature notebook, and the `input_path` widget added by Aysha is what Nour used to run the controlled failure test.

### Reused code (Phase 1)

- **Aysha Ghannam:** none.
- **Nour Ben Ayed:** none.

---

## 6. Model and evaluation (Phase 2)

### Model and why

- **Candidate model:** scikit-learn `RandomForestRegressor`, trained on the four Phase 1 features.
- **Why a Random Forest:** the hypothesis names it. It also fits the data well: it can learn how much to trust an average depending on its count (a book average from 3 ratings versus 30,000), it handles the heavy-tailed counts without scaling, and it needs little tuning.
- **Why these features:** reader and book histories are the information available for a known reader and book. Averages are paired with counts because half of the books have fewer than 5 ratings (section 4).
- **Preprocessing:** none is learned. The features are passed unscaled and only cast to float64, so there is no fitted preprocessing to preserve beyond the model itself.

### Baselines

| Baseline | Rule | Role |
|---|---|---|
| Book average | Predict the book's training average; the overall training mean (3.9395) for unseen books | The baseline in the hypothesis |
| Reader average | Predict the reader's training average | Reference only |
| Global mean | Predict 3.9395 for every row | Reference only |

The validation and test feature tables already hold the full training averages, so the book-average baseline is the `book_avg_rating` column.

### Data version and split

- **Frozen data.** The Phase 1 job deletes and recopies the feature folders on every run, so all Phase 2 work reads a frozen, never-replaced copy: `features_frozen_v1/` (manifest: [`manifests/features_frozen_v1.json`](manifests/features_frozen_v1.json)), registered as `features_train_v1_frozen`, `features_validation_v1_frozen` and `features_test_v1_frozen`. Row counts: 83,638,178 train, 10,457,550 validation, 10,455,821 test.
- **Split rule.** The Phase 1 hash of (`user_id`, `book_id`) into 100 buckets (0-79 train, 80-89 validation, 90-99 test). The rule is deterministic and tied to the frozen data, so split membership is reproducible.
- **Why this split fits the expected use.** The model predicts the rating a known reader would give a book they have not rated, so readers and books appearing in more than one split matches how it will be used. The dataset has no timestamp, so a time-based split was not possible.
- **What the split does not test:** performance on brand-new readers (a group-based split), or on future ratings. Books with no training history make up 0.65% of the test rows; readers with no history are rare.
- **Model choices were made on validation only.** The test split was read once, for the final model.

### Leakage prevention

- All features come from training rows only; validation and test rows use the full training aggregates.
- Each training row's own rating is removed from its features (section 4), so the target is not inside its own features.
- The aggregates a caller needs at prediction time are saved from the training split alone (section 7), so the features are available at prediction time and use no later information.

### Sampling for training

Training a Random Forest on all 83.6 million training rows was not practical on the 4-core, 16 GB driver, so the model was trained on a reproducible sample.

| Sample | Rule | Rows |
|---|---|---:|
| Training | `xxhash64(user_id, book_id, 'sample-v1') % 1000 < 25` on the frozen train split (about 2.5%) | 2,090,485 |
| Validation (model choices only) | Same rule with cutoff 100 (about 10%) | 1,043,908 |
| Test (final evaluation) | None: the full test split | 10,455,821 |

The rule uses only the row's IDs, so the same rows are selected on every run. The sample's mean rating (3.9397) matches the full training mean (3.9395).

**Limitations of the sample.** The model sees about 2.5% of the training rows. The random sample could miss rare readers and books, and a larger sample may give a slightly different model.

### Training, tuning and run IDs

All runs are logged in MLflow (experiment `2825461051145532`, notebook `06_train_random_forest`) with parameters, seed, data version, sampling rule and package versions. Seed: 42. Loss: squared error (the default; absolute-error training is far slower at this size), judged by MAE. `max_features` was 1.0 in every run.

| Run | Trees | Depth | Min leaf | Validation sample MAE | Fit time | Run ID |
|---|---:|---:|---:|---:|---:|---|
| `rf_v1_first_model` (**selected**) | 100 | 12 | 50 | 0.6618 | 411 s | `b80c285cc4ea42febd3ef8e5cc88e1a0` |
| `rf_tune_1_depth12_leaf50` | 50 | 12 | 50 | 0.6619 | 202 s | `c6de5413a6bc44f9a6aad97653071470` |
| `rf_tune_3_depth12_leaf200` | 50 | 12 | 200 | 0.6623 | 202 s | `a8482250fbd649beb3fea92d7b0e5cc1` |
| `rf_tune_2_depth16_leaf50` | 50 | 16 | 50 | 0.6628 | 260 s | `d42affbe186f48ec9de8b278884e0845` |
| `rf_tune_4_depth20_leaf100` | 50 | 20 | 100 | 0.6637 | 274 s | `d226663ab0f94517ade5d6f92f1bbe60` |

On the same validation sample the book-average baseline scored 0.7561 and the reader-average 0.6931. Deeper trees were slightly worse (mild overfitting), leaf size barely mattered, and 100 trees were no better than 50. The whole spread is about 0.002 with one seed per setting, so the model is insensitive to these settings. The selected model has the lowest validation MAE and the simplest depth.

**Final model:** 100 trees, depth 12, minimum leaf size 50, seed 42. Logged model ID `m-acf95ca40bf34137878254f901870a15`.

**Environment:** Databricks Runtime 18.3, Python 3.12.3, Spark 4.1.0, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, mlflow 3.8.1, driver with 4 cores.

### Validation baselines (full validation split)

| Predictor | MAE | RMSE |
|---|---:|---:|
| Book average | 0.7554 | 0.9480 |
| Reader average | 0.6928 | 0.8859 |
| Global mean | 0.7640 | 0.9862 |

### Test results (hypothesis check)

Both the model and the baselines were evaluated on the same untouched test split (10,455,821 rows), once, after the model was chosen. Results file: `model_results/test_results_v1.json`.

| Predictor | Test MAE | Test RMSE |
|---|---:|---:|
| **Random Forest** | **0.6609** | **0.8481** |
| Book-average baseline | 0.7550 | 0.9475 |
| Reader-average (reference) | 0.6925 | 0.8857 |
| Global mean (reference) | 0.7637 | 0.9859 |

The Random Forest's absolute error is lower than the baseline's by 0.0941 per rating on average (95% confidence interval 0.0938 to 0.0943), a 12.46% reduction. It also beats both reference baselines. The test MAE (0.6609) is close to the validation sample MAE (0.6618), so tuning did not overfit the validation sample.

**Hypothesis outcome: supported.** The Random Forest achieves a lower test MAE than the book-average baseline. The confidence interval reflects test-set sampling only; it does not include variation from the training sample or the seed.

### Error analysis

**Slice: how many training ratings the book has.** Predictions on the full test split, grouped by the book's training rating count.

| Book's training ratings | Test rows | Share of test | Baseline MAE | Random Forest MAE | Improvement |
|---|---:|---:|---:|---:|---:|
| 0 (unseen book) | 68,180 | 0.65% | 0.8487 | 0.7442 | 0.1045 |
| 1-4 | 296,096 | 2.83% | 0.8734 | 0.6910 | 0.1824 |
| 5-19 | 714,896 | 6.84% | 0.7758 | 0.6616 | 0.1142 |
| 20-99 | 1,393,657 | 13.33% | 0.7532 | 0.6449 | 0.1083 |
| 100-999 | 2,835,060 | 27.11% | 0.7420 | 0.6398 | 0.1022 |
| 1000+ | 5,147,932 | 49.24% | 0.7517 | 0.6740 | 0.0777 |

The model helps most where the book average is least reliable (1-4 ratings, improvement 0.18), and still helps for unseen books, where it can use the reader's history. The gain is smallest for the most-rated books, whose error is still about 0.67, which may reflect more mixed opinions on popular books. Books with fewer than 5 ratings are half of all books (section 4) but only 3.48% of test rows, because popular books receive most of the ratings.

**By true rating.**

| True rating | Test rows | Share | Baseline MAE | Random Forest MAE | Average prediction |
|---|---:|---:|---:|---:|---:|
| 1 | 204,904 | 1.96% | 2.7012 | 2.4141 | 3.414 |
| 2 | 619,192 | 5.92% | 1.7491 | 1.4867 | 3.486 |
| 3 | 2,330,356 | 22.29% | 0.8500 | 0.6858 | 3.662 |
| 4 | 3,750,399 | 35.87% | 0.2417 | 0.3353 | 3.915 |
| 5 | 3,550,970 | 33.96% | 0.9493 | 0.7434 | 4.257 |

The model is **worse than the baseline for true 4-star ratings** (0.3353 against 0.2417): the baseline predicts about 3.9, next to the most common rating. Predictions are compressed toward the middle, so the extremes are hard: true 1-star ratings are predicted at 3.41 on average, and their error is the largest.

**Representative errors.** The ten largest errors are all true 1-star ratings predicted at about 4.99, from readers whose training average is about 4.99 (91 to 8,715 ratings each). These are readers who almost always give 5 stars. The features cannot anticipate such a rating, which may be genuine disagreement or a one-off.

| user_id | book_id | True | Predicted | Reader average (ratings) | Book average (ratings) | Absolute error |
|---:|---:|---:|---:|---:|---:|---:|
| 341061 | 972735 | 1 | 4.998 | 4.994 (177) | 4.167 (12) | 3.998 |
| 141311 | 16364 | 1 | 4.996 | 4.994 (2,254) | 3.762 (2,336) | 3.996 |
| 72944 | 11029 | 1 | 4.993 | 4.988 (8,715) | 4.086 (1,402) | 3.993 |

A random sample of test rows (seed 42) shows typical behaviour:

| user_id | book_id | True | Predicted | Reader average (ratings) | Book average (ratings) | Absolute error |
|---:|---:|---:|---:|---:|---:|---:|
| 59666 | 960 | 4 | 3.924 | 3.814 (811) | 4.055 (330) | 0.076 |
| 384974 | 12282 | 5 | 4.879 | 4.789 (279) | 4.209 (411) | 0.121 |
| 668549 | 534 | 3 | 3.706 | 3.609 (46) | 3.992 (2,358) | 0.706 |
| 32455 | 146002 | 5 | 3.173 | 3.105 (486) | 3.979 (328) | 1.827 |
| 258030 | 1509 | 2 | 4.009 | 4.306 (85) | 3.646 (2,282) | 2.009 |

In these rows the prediction stays close to the reader's average, with a smaller adjustment from the book average. This matches the reader-average baseline being close to the model (0.6925 against 0.6609), and suggests the model relies mostly on the reader's average. This is read from a small sample of rows, not measured.

### Limitations

- Trained on a 2.5% random sample of the training rows, with squared-error loss.
- The split is random per reader-book pair and the data has no timestamps, so the result does not show performance on new readers or on future ratings.
- The model is worse than the baseline on true 4-star ratings, and large errors remain at the extremes (1 and 2 stars).
- The features are only averages and counts, so the model cannot anticipate a reader who rates against their usual pattern.
- Only one seed per setting was run, so small differences between settings are not meaningful.

### How to run Phase 2

1. `05_freeze_and_baseline`: freezes the features once (a rerun prints "ALREADY FROZEN" and copies nothing), registers the three frozen tables, and computes the validation baselines.
2. `06_train_random_forest`: builds the samples, trains the first model, runs the tuning grid, evaluates once on the test split in chunks, runs the error analysis, checks the exported model against the saved test predictions, builds the 20 fixed inputs, and saves the feature lookup.
3. Use a cluster with at least 4 cores and 16 GB on the driver. The test evaluation runs in ten chunks (see section 8).

---

## 7. Traceability and deployment (Phase 2)

### Traceability of the selected model

| Item | Value |
|---|---|
| Model | scikit-learn `RandomForestRegressor`, saved with MLflow (`model.pkl`, 34,799,055 bytes) |
| Training run ID | `b80c285cc4ea42febd3ef8e5cc88e1a0` (run name `rf_v1_first_model`) |
| Logged model ID | `m-acf95ca40bf34137878254f901870a15` |
| MLflow experiment | `2825461051145532` |
| Code commit | `be407b10a342113f4035f8efe4d423db68611d4a` (original training notebook upload) |
| Data version | `features_frozen_v1` ([manifest](manifests/features_frozen_v1.json)) |
| Parameters and seed | 100 trees, depth 12, min leaf 50, `max_features=1.0`, seed 42 |
| Metrics | Test MAE 0.6609, RMSE 0.8481 (section 6) |
| Limitations | Section 6 |
| Registered model in Azure ML | `bookrating-rf-v1`, version 1 |
| Deployed model version | `bookrating-rf-v1` version 1, reported by the endpoint as `bookrating-rf-v1_1` |

The model's environment file `requirements.txt` pins `mlflow==3.8.1`, `cloudpickle==3.0.0`, `pandas==2.2.3`, `psutil==5.9.0` and `scikit-learn==1.6.1`. The model was saved with Python 3.12.3. There is no fitted preprocessing to preserve. The model files are stored in the MLflow run, and the same files are registered in Azure ML as `bookrating-rf-v1`.

### Offline checks of the exported model (before deployment)

- The model loaded from MLflow reproduces its saved test predictions on all 20 fixed inputs with a largest difference of 1.33e-15.
- The feature lookup (below) reproduces the features of all 20 fixed inputs with zero difference.

### Deployment

```mermaid
flowchart LR
    A["Frozen features<br/>features_frozen_v1"] --> B["Databricks notebook 06<br/>train and evaluate"]
    B --> C["MLflow run and logged model"]
    C --> D["Azure ML registered model<br/>bookrating-rf-v1, version 1"]
    D --> E["Managed online endpoint<br/>bookrating-endpoint / rf-deploy-v1"]
```

| Item | Value |
|---|---|
| Route | Azure ML managed online endpoint (Lab 10 route), created with the Azure CLI |
| Registered model | `bookrating-rf-v1`, version 1 (scikit-learn Random Forest) |
| Endpoint | `bookrating-endpoint` (key authentication) |
| Deployment | `rf-deploy-v1` |
| Compute | `Standard_DS2_v2`, 1 instance, Qatar Central |
| Scoring script | [`deployment/score.py`](deployment/score.py): checks the input and returns predictions |
| Configuration | [`deployment/deploy.yml`](deployment/deploy.yml), [`deployment/conda.yaml`](deployment/conda.yaml), [`deployment/MLmodel`](deployment/MLmodel) |

The endpoint key is not stored in this repository. It is fetched with the `get-credentials` command in "Run the endpoint tests" below.

### Input contract

The endpoint accepts **computed features, not raw records.** Send the four features for each row, not `user_id` or `book_id`.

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
  "model_version": "bookrating-rf-v1_1",
  "predictions": [
    {"row_id": "r01", "predicted_rating": 3.704857192378488}
  ]
}
```

| Field | Type | Valid values |
|---|---|---|
| `row_id` | string, optional | Sent back in the answer so predictions can be matched to inputs |
| `reader_avg_rating` | number | 1.0 to 5.0 |
| `reader_rating_count` | number | Whole number, 0 or more |
| `book_avg_rating` | number | 1.0 to 5.0 |
| `book_rating_count` | number | Whole number, 0 or more |

All four numeric fields are required. The output is one decimal rating per input row, in input order.

**Error behavior.** Bad input returns a message such as `{"error": "reader_avg_rating must be a number between 1.0 and 5.0. Got: 7"}`. Azure shows it as HTTP 424 with the header `ms-azureml-model-error-statuscode: 400`, which means the scoring script rejected the input. The body comes back as JSON inside a string, so use `json.loads` if `response.json()` returns a string.

### How a caller computes the four features

The training aggregates are saved so features can be computed for any reader and book.

| Item | Location |
|---|---|
| Reader table | `dsai3202_databricks.proj_bookrating.reader_train_agg_v1` (`user_id`, `reader_sum`, `reader_cnt`), folder `feature_lookup_v1/reader/` |
| Book table | `dsai3202_databricks.proj_bookrating.book_train_agg_v1` (`book_id`, `book_sum`, `book_cnt`), folder `feature_lookup_v1/book/` |
| Manifest | `feature_lookup_v1/_manifest.json`: 83,638,178 training rows, 810,240 readers, 2,205,361 books, global mean `3.939455221035542` |

Rule (the same one used for validation and test rows):

- `reader_rating_count` is `reader_cnt`, or 0 if the reader is not in the table.
- `reader_avg_rating` is `reader_sum / reader_cnt`, or the global mean `3.939455221035542` when the count is 0.
- The book features are computed the same way from `book_sum` and `book_cnt`.

### Run the endpoint tests

```bash
export SCORING_URI=$(az ml online-endpoint show --name bookrating-endpoint --query scoring_uri -o tsv)
export KEY=$(az ml online-endpoint get-credentials --name bookrating-endpoint --query primaryKey -o tsv)
python test_consistency.py
python test_invalid_and_performance.py
```

### Cleanup and redeployment

The endpoint costs about $0.137 per hour, so it is deleted when not in use:

```bash
az ml online-endpoint delete --name bookrating-endpoint --yes --no-wait
```

The model stays registered, so to redeploy:

```bash
az ml online-endpoint create --name bookrating-endpoint --auth-mode key
az ml online-deployment create --file deploy.yml --all-traffic
```

Then get the new key with the `get-credentials` command above and run the tests again.

---

## 8. Verification and resource use (Phase 2)

### Deployed endpoint checks

| Check | Result |
|---|---|
| Valid input | HTTP 200; row `r01` predicted 3.704857192378488, with model version `bookrating-rf-v1_1` |
| Invalid input | 9 invalid cases tested (including missing fields, out-of-range ratings and invalid counts). All passed: HTTP 424, model status 400, clear error message |
| Offline vs deployed consistency | The 20 rows of [`handoff/fixed_inputs_v1.csv`](handoff/fixed_inputs_v1.csv), matched by `row_id`, absolute tolerance 1e-6: **PASS**, 20 of 20 rows within tolerance, largest difference in the latest test 8.8817841970e-16 |
| Performance | 50 calls, 0 errors: median 85 ms, 95th percentile 172 ms, maximum 178 ms |

The consistency check compares the deployed predictions with the saved model's predictions on the same fixed inputs and the same model version. The latency was measured from a laptop, so it includes network time. Latency target: The target set before testing was < 500 ms per request. The results met this target (median 85 ms, p95 172 ms)

### Resource choices

**Modeling: a 2.5% training sample.** Training one 100-tree forest on the 2,090,485-row sample took 411 seconds on the 4-core driver. The full training split is about 40 times larger (83,638,178 rows), so the same forest would take at least several hours and would not fit in the driver's 16 GB, which is why the model is trained on a sample. The tuning runs show the cost of model size directly: 50 trees took 202 seconds against 411 seconds for 100 trees, for a validation MAE difference of 0.0001. The estimate for the full split is a scaled estimate, not a measurement; a larger sample was not tested.

**Modeling: chunked test evaluation.** The test split is evaluated in ten chunks of about 1.05 million rows. The first attempt loaded all 10.4 million rows into one pandas table and the driver ran out of memory. The chunked version completed in 158 seconds and gives the same totals.

**Deployment: one small instance, deleted when idle.** The endpoint runs on a single `Standard_DS2_v2` instance, which costs about $0.137 per hour. One instance was enough for the measured latency (median 85 ms, 95th percentile 172 ms over 50 calls). To avoid paying for an idle endpoint, it is deleted when not in use and redeployed from the registered model with two commands (see "Cleanup and redeployment" in section 7).

### Cleanup

- **Databricks:** stop the cluster when not in use. Keep `features_frozen_v1/`, its manifest, `model_results/`, `feature_lookup_v1/`, `handoff/`, the MLflow runs and the three frozen tables. The deployment and later checks depend on them. Temporary model downloads are written to a temporary folder and are not kept.
- **Azure ML:** delete the endpoint when not in use; keep the registered model `bookrating-rf-v1`. Commands are in section 7.

### Contributions (Phase 2)

#### Aysha Ghannam: modeling and evaluation

| Area | Work | Files |
|---|---|---|
| Data versioning | Froze the Phase 1 feature outputs with a manifest, registered the three frozen tables | [`notebooks/05_freeze_and_baseline.py`](notebooks/05_freeze_and_baseline.py) |
| Baselines | Computed the book-average, reader-average and global-mean baselines on validation | Same notebook |
| Training and tuning | Built the reproducible samples, trained the Random Forest, ran the tuning grid, logged every run in MLflow | [`notebooks/06_train_random_forest.py`](notebooks/06_train_random_forest.py) |
| Final evaluation | Evaluated the model and baselines once on the test split (in chunks), with a paired confidence interval | Same notebook |
| Error analysis | Slice by book history, by true rating, representative errors | Same notebook |
| Handoff for deployment | Checked the exported model against saved predictions, built the 20 fixed inputs, saved the feature lookup, wrote the handoff note | [`docs/handoff_to_nour.md`](docs/handoff_to_nour.md), [`handoff/fixed_inputs_v1.csv`](handoff/fixed_inputs_v1.csv) |
| Documentation | Sections 6 and the modeling parts of sections 7 and 8, and the combined README | `README.md` |

#### Nour Ben Ayed: deployment and service testing

| Area | Work | Files |
|---|---|---|
| Registration | Registered the model from the handoff in Azure ML as `bookrating-rf-v1`, version 1, with the Azure CLI | [`deployment/MLmodel`](deployment/MLmodel) |
| Scoring script | Wrote `score.py`, which loads the model and checks every request: required fields, averages from 1 to 5, whole non-negative counts. It returns a clear error with model status 400 for bad input. | [`deployment/score.py`](deployment/score.py) |
| Deployment | Deployed `rf-deploy-v1` on `bookrating-endpoint` (`Standard_DS2_v2`, 1 instance, Qatar Central) and committed the deployment and environment settings | [`deployment/deploy.yml`](deployment/deploy.yml), [`deployment/conda.yaml`](deployment/conda.yaml) |
| Consistency test | Sent the 20 fixed inputs to the live endpoint and compared them with the offline predictions (20 of 20 within 1e-6, largest difference in the latest test 8.8817841970e-16) | [`deployment/test_consistency.py`](deployment/test_consistency.py) |
| Invalid-input and latency tests | Ran 9 invalid requests (all handled correctly) and 50 timed calls (median 85 ms, 95th percentile 172 ms, no errors) | [`deployment/test_invalid_and_performance.py`](deployment/test_invalid_and_performance.py) |
| Cost and cleanup | Documented the endpoint cost and the delete and redeploy commands | Section 7 |

### Reused code (Phase 2)

- **Aysha Ghannam:** none from the labs.
- **Nour Ben Ayed:** none 

---

## 9. AI use

| Contributor | AI tool | What I asked | What it returned | What I changed or verified |
|---|---|---|---|---|
| Aysha Ghannam | ChatGPT | Help writing and debugging the PySpark and SQL cleaning code. | Drafted validation, duplicate checks, rating filters, Parquet export and table registration code. Suggested a fix for the unsupported write mode. | Applied the fix and ran the notebook in Databricks. Verified 104,551,549 cleaned ratings and confirmed that the rerun reused the existing data and report. |
| Aysha Ghannam | ChatGPT | Help writing a missing-column test and checking the raw ingestion rerun guard. | Drafted the validation test and a check comparing raw file metadata before and after skipping the upload. | Verified that the test rejected input missing `rating` and left the published files unchanged. Confirmed that the raw file's path, size and modification time stayed unchanged. |
| Aysha Ghannam | ChatGPT | Help writing the exploratory data analysis code. | Drafted code for rating distributions, reader and book activity, correlation and storage measurements. | Ran the analysis on the full cleaned dataset and checked the outputs. Interpreted the 88.65% reduction as the combined effect of filtering and changing the file format. |
| Aysha Ghannam | ChatGPT | Help adding a configurable input path for the failure test. | Suggested an `input_path` widget that defaults to the Goodreads CSV. | Added the widget so the job could use a separate CSV for the controlled failure. |
| Aysha Ghannam | ChatGPT | Help combining both contributors' README sections and checking the training fallback. | Organized the shared README, clarified the fallback from the feature code, and identified filename mismatches in links. | Used the combined draft to document each contributor's work separately and describe the fallback implemented in the feature notebook. |
| Aysha Ghannam | Claude | Format and organize my final Phase 1 README under the required headings. | Reformatted the README into the required structure with tables and a diagram. | Checked the content, numbers, paths and links against my own files and corrected anything that did not match what we did. |
| Aysha Ghannam | Claude | Write the code for my Phase 2 modeling and evaluation work and guide me through it step by step: freezing the Phase 1 features with a manifest, computing the baselines, building the hash-based training and validation samples, training the Random Forest, the tuning grid with MLflow logging, the single test evaluation, the error analysis, the export check, the 20 fixed example inputs, the feature lookup tables and the handoff note for Nour. | Databricks notebook cells (`05_freeze_and_baseline` and `06_train_random_forest`) with an explanation of what each cell does and why, the sampling rule, the tuning grid, the error analysis queries, and the handoff note with the input contract, environment and feature rules. | Ran every cell in Databricks and checked each output: frozen row counts matched Phase 1, the baseline and test MAE values, the sample sizes, the 1.33e-15 prediction difference of the exported model, and the zero-difference feature lookup check. Chose the final model from the validation results only and read the test split once. |
| Aysha Ghannam | Claude | Rearrange my README and combine it with Nour's README. | Merged the Phase 1 README with the Phase 2 sections (Model and evaluation, Traceability and deployment, Verification and resource use), combined Nour's deployment README with my results and scripts, added the contributions and AI use sections, and wrote the final combined README. | Checked the numbers, paths and links against my notebook outputs, Nour's README and the repository files, and corrected anything that did not match what we did. |
| Aysha Ghannam | Claude | Help fix the errors I got while running the Phase 2 notebooks. | Explained each error and gave a fix. (1) `NameError: name 'mlflow' is not defined` and (2) `NameError: name 'FEATURES' is not defined`: the notebook session had reset and lost its imports and variables, fixed with a setup cell and self-contained cells. (3) "The spark driver has been killed unexpectedly": loading all 10.4 million test rows into pandas at once ran out of memory, fixed by evaluating the test split in ten chunks with running totals. (4) `PermissionError: [Errno 13] Permission denied: '/local_disk0/rf_v1_model'` when downloading the model, fixed by using a temporary folder. (5) `SparkSecurityException INSUFFICIENT_PERMISSIONS: User does not have permission SELECT on any file` when copying the downloaded model to storage, fixed by skipping the copy and keeping the model in the MLflow run. | Reran each fixed cell and confirmed it completed: the chunked evaluation processed all 10,455,821 test rows, the model download and export check passed, and the model is available to Nour from the MLflow run. |
| Aysha Ghannam | ChatGPT | Review the Phase 2 README against the assignment requirements and identify missing documentation. | Identified unfinished placeholders, missing supporting files, and documentation inconsistencies. | Reviewed the suggestions, uploaded the missing supporting files, updated the training commit SHA, and coordinated with Nour to complete the remaining sections. |
| Nour Ben Ayed | Claude | Help planning Phase 1 and writing the split and feature code. | Drafted the hash split and four training-only features, with each training row's own rating removed from its history features. | Ran the notebook in Databricks, verified the split totals and absence of overlap, and tested target exclusion on a small example. |
| Nour Ben Ayed | Claude | Help writing feature checks, staging, publication and table registration. | Drafted checks for missing and non-finite values, rating ranges, nonnegative counts and row totals, plus staging and table registration steps. | Ran the checks, found zero bad rows and verified the counts in all three published tables. |
| Nour Ben Ayed | Claude | Help setting up the job and testing failure using Aysha's `input_path` widget. | Suggested job setup steps, the parameter override and a CSV fixture without `rating`. | Ran the job four times and verified the successful run, unchanged rerun counts, skipped feature task on bad input and successful recovery. |
| Nour Ben Ayed | Claude | Help understanding the Phase 2 steps from Lab 10 and Aysha's handoff. | Explained the order of the steps and helped when I got stuck. | Did the steps myself in Azure ML with the Azure CLI: registered the model and deployed `rf-deploy-v1` on `bookrating-endpoint`. |
| Nour Ben Ayed | Claude | Help with the input checks in the scoring script. | Suggested checks for missing fields, ratings from 1 to 5 and whole non-negative counts, and a way to set the error status code. | Used and edited the script, redeployed, and checked that a valid request returns 200 and bad requests return 424 with model status 400. |
| Nour Ben Ayed | Claude | Help with the test scripts. | Suggested the test cases and helped fix an indentation error. | Ran the tests on the live endpoint: 20 of 20 rows within 1e-6 (largest difference 1.33e-15), 9 of 9 invalid cases passed, median 85 ms and p95 172 ms. |
