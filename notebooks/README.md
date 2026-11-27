# Project notebooks and execution instructions

See the [main project README](../README.md) for setup, full run instructions, job tests, and results.

## Phase 1 notebooks

| Notebook | Owner | Purpose |
|---|---|---|
| `00_check_project_access` | Aysha | Checks that Databricks can read the raw Goodreads CSV. |
| `01_clean_goodreads` | Aysha | Validates the raw data and publishes the cleaned ratings table. |
| `02_prepare_features` | Nour | Creates reproducible splits and publishes training, validation, and test features. |
| `03_eda_goodreads` | Aysha | Analyzes the cleaned ratings and compares raw CSV and cleaned Parquet storage sizes. |
| `04_verify_ingestion_rerun` | Aysha | Checks that the existing raw CSV is skipped and left unchanged. |

## Phase 2 notebooks

| Notebook | Owner | Purpose |
|---|---|---|
| `05_freeze_and_baseline` | Aysha | Copies the Phase 1 feature outputs to a frozen copy (`features_frozen_v1`), writes its manifest, and computes the baselines on the validation split only. |
| `06_train_random_forest` | Aysha | Trains and tunes the Random Forest on a hash-based 2.5% sample, logs runs to MLflow, and scores the test split once. |

Registering the model in Azure ML, deploying the endpoint, and testing it are done by Nour. Those files are in the deployment folder and are described in the main README.

## Run order

- **Automated pipeline:** Run `proj-bookrating-phase1`. The job runs `01_clean_goodreads` and then `02_prepare_features`.
- **Manual pipeline:** Run `01_clean_goodreads` first. Once the cleaned table exists, run `02_prepare_features` for features or `03_eda_goodreads` for analysis. EDA does not need the feature outputs.
- **Separate checks:** Use `00_check_project_access` to check storage access and `04_verify_ingestion_rerun` to verify that the existing raw file stays in place.
- **Phase 2:** Run `05_freeze_and_baseline` first, then `06_train_random_forest`. Run `05` only once. The Phase 1 job deletes and rewrites the live feature folders, so `06` reads the frozen copy, which is never replaced.
