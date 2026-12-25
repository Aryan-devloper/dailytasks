# Network Intrusion Detection using Machine Learning

## Aim
Build a beginner-friendly binary classifier using the provided NSL-KDD CSV files. The project audits data, removes leakage-prone fields, one-hot encodes categories, scales numeric features with training-only statistics, compares three models on a validation split, and evaluates the selected model on the test set.

## How to run
1. Use Python 3.9 or newer.
2. Open a terminal in this folder.
3. Install dependencies: `python -m pip install -r requirements.txt`
4. Run the full workflow: `python main.py`
5. Open `network_intrusion_detection.ipynb` in Jupyter or VS Code to follow the steps interactively.

## Files
- `main.py`: reproducible training, validation, evaluation, reports and figures.
- `network_intrusion_detection.ipynb`: step-by-step project notebook.
- `nslkdd_train.csv`, `nslkdd_test.csv`: input data (43 columns including `label` and `difficulty`).
- `results/`: generated model pipeline, metrics tables, report and graphs.
- `project_bundle.zip`: complete distributable project, generated when the main script finishes.

## What the workflow does
- Maps `normal` to 0 and every other label to 1.
- Drops `label` (the target), `difficulty` (dataset annotation), and `num_outbound_cmds` (constant zero in these files).
- One-hot encodes `protocol_type`, `service`, and `flag`; unknown categories are ignored safely.
- Scales numeric measurement features within a scikit-learn pipeline, so scaling statistics are learned only from each training portion.
- Passes binary indicators through without scaling.
- Selects Logistic Regression, Decision Tree, or Random Forest using validation F1, then evaluates the selected pipeline on the untouched test set.
- Saves the preprocessing and model together in `results/best_model_pipeline.joblib`.

## Words to know
- One-hot encoding: turns a text value into 0/1 columns.
- Scaling: changes numeric measurements to mean 0 and standard deviation 1 using training data only.
- Data leakage: the model sees information that gives away the answer.

## Reuse the saved model
The saved pipeline accepts a pandas DataFrame containing the raw feature columns (before one-hot encoding or scaling). Remove `label`, `difficulty`, and `num_outbound_cmds` before calling `predict`; unseen categorical values are handled by the fitted encoder.

```python
import joblib

pipeline = joblib.load("results/best_model_pipeline.joblib")
prediction = pipeline.predict(raw_feature_rows)
```

For measured metrics, see `results/project_report.md` after running the project. Test results are reported by the script; no scores are assumed in advance.
