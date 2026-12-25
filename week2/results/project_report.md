# Project Report: Network Intrusion Detection using Machine Learning

## Aim
Build a binary classifier that distinguishes normal NSL-KDD connections from attacks. Encode protocol, service and flag, scale numeric features using training data only, compare three models, and evaluate the selected model on the separate test set.

## Theory
Supervised machine learning learns a mapping from labeled network-connection features to a target. Here, `normal` is class 0 and every attack label is class 1. One-hot encoding represents categories as indicator columns. Standard scaling subtracts each training feature's mean and divides by its training standard deviation. A preprocessing-and-model pipeline prevents the validation or test rows from influencing these statistics.

## Leakage and feature review
- `label` is the answer and is never included in the model inputs.
- `difficulty` is NSL-KDD benchmark annotation rather than a connection-time feature, so it is excluded to avoid metadata leakage.
- `num_outbound_cmds` is constant zero in the supplied NSL-KDD records and adds no useful information.
- No conventional row/connection identifier was found in the input feature names.
- Binary indicator columns are passed through; continuous numeric features are scaled; `protocol_type`, `service`, and `flag` are one-hot encoded. Unseen categories are ignored safely.

## Algorithm
1. Read and audit the CSV files.
2. Convert labels to binary targets and remove answer/metadata columns.
3. Split only the training CSV into stratified training and validation portions.
4. Fit Logistic Regression, Decision Tree and Random Forest pipelines on the training portion; compare their validation F1 scores.
5. Select the highest-validation-F1 model and refit its pipeline on all training data.
6. Evaluate that final fitted pipeline once on the held-out test CSV; save metrics, plots and the pipeline.

## Code and output
Run `python main.py` from this project directory. Training rows: **125,973**; test rows: **22,544**.

### Validation comparison
| model | accuracy | precision | recall | f1_score |
| --- | --- | --- | --- | --- |
| Random Forest | 0.9991 | 0.9993 | 0.9987 | 0.9990 |
| Decision Tree | 0.9987 | 0.9985 | 0.9987 | 0.9986 |
| Logistic Regression | 0.9719 | 0.9761 | 0.9633 | 0.9697 |

Selected model by validation F1: **Random Forest**

### Final test metrics
| index | accuracy | precision | recall | f1_score |
| --- | --- | --- | --- | --- |
| Test | 0.7823 | 0.9681 | 0.6386 | 0.7696 |

### Final test confusion matrix
Rows are actual classes; columns are predicted classes.

| index | Predicted normal | Predicted attack |
| --- | --- | --- |
| Actual normal | 9441 | 270 |
| Actual attack | 4638 | 8195 |

### Sample prediction
First test row: actual class **attack**, predicted class **attack**.

### Representative code
```python
pipeline = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("continuous", StandardScaler(), continuous_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ("binary", "passthrough", BINARY_COLUMNS),
    ])),
    ("classifier", selected_model),
])
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
```

### Unseen test categories
Test categories not observed while fitting the final preprocessor: protocol_type: 0, service: 0, flag: 0.

## Outputs
- `best_model_pipeline.joblib`: fitted encoding, scaling, and selected classifier as one reusable pipeline.
- `validation_results.csv` and `test_metrics.csv`: result tables.
- `class_counts.csv`: target distribution.
- `class_distribution.png`, `validation_model_comparison.png`, and `test_confusion_matrix.png`: graphs.

## Limitations
This is binary classification, so attack subtypes are combined. The held-out NSL-KDD test set includes attack types/categories that may be absent from training; unknown categorical values are handled, but novel real-world traffic patterns can still reduce performance. Accuracy can hide missed attacks when classes are imbalanced, so precision, recall and F1 are also reported. Benchmark results do not guarantee performance on live networks.

## Conclusion
The model was selected using training-derived validation data and evaluated on the independent test CSV. The measured test scores above describe this run only. The saved pipeline can transform raw feature rows consistently at prediction time.
