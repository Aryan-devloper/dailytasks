"""Train and evaluate beginner-friendly NSL-KDD intrusion detection models."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
TRAIN_FILE = ROOT / "nslkdd_train.csv"
TEST_FILE = ROOT / "nslkdd_test.csv"
TARGET_COLUMN = "label"
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]
BINARY_COLUMNS = [
    "land",
    "logged_in",
    "root_shell",
    "su_attempted",
    "is_host_login",
    "is_guest_login",
]
LEAKAGE_OR_UNUSABLE_COLUMNS = ["label", "difficulty", "num_outbound_cmds"]
CLASS_NAMES = ["normal", "attack"]


def load_data():
    """Load both CSV files and check that they have the expected target."""
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    for name, frame in [("training", train), ("test", test)]:
        if TARGET_COLUMN not in frame.columns:
            raise ValueError(f"The {name} CSV must contain a 'label' column.")

    if set(train.columns) != set(test.columns):
        raise ValueError("Training and test CSVs do not contain the same columns.")
    test = test[train.columns]
    return train, test


def show_data_audit(train, test):
    """Print the requested dataset health checks before any preprocessing."""
    for name, frame in [("Training", train), ("Test", test)]:
        print(f"\n{name} data")
        print(f"Shape: {frame.shape}")
        print("Data types:\n", frame.dtypes.to_string())
        print(f"Missing values: {int(frame.isna().sum().sum())}")
        print(f"Duplicate rows: {int(frame.duplicated().sum())}")
        print("Class counts:\n", frame[TARGET_COLUMN].value_counts(dropna=False).to_string())


def make_target(labels, data_name):
    """Map the normal class to 0 and every known attack class to 1."""
    cleaned = labels.astype("string").str.strip().str.lower()
    if cleaned.isna().any() or (cleaned == "").any():
        raise ValueError(f"{data_name} labels contain missing or empty values.")
    if "normal" not in set(cleaned):
        raise ValueError(f"{data_name} labels do not contain the 'normal' class.")
    target = (cleaned != "normal").astype("int64")
    print(
        f"{data_name} target counts (0=normal, 1=attack): "
        f"{target.value_counts().sort_index().to_dict()}"
    )
    return target


def remove_leakage_and_metadata(frame, data_name):
    """Drop the answer, dataset-only difficulty metadata and a constant feature."""
    missing_columns = set(LEAKAGE_OR_UNUSABLE_COLUMNS) - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{data_name} is missing required columns: {sorted(missing_columns)}")
    if not (frame["num_outbound_cmds"] == 0).all():
        raise ValueError(
            f"{data_name} num_outbound_cmds is not constant zero; review this feature "
            "before excluding it."
        )

    feature_frame = frame.drop(columns=LEAKAGE_OR_UNUSABLE_COLUMNS)
    identifier_columns = [
        column
        for column in feature_frame.columns
        if column.lower() in {"id", "connection_id", "record_id", "row_id"}
    ]
    if identifier_columns:
        feature_frame = feature_frame.drop(columns=identifier_columns)
    print(
        f"{data_name} removed columns: {LEAKAGE_OR_UNUSABLE_COLUMNS}"
        + (f", {identifier_columns}" if identifier_columns else "")
    )
    return feature_frame


def get_feature_groups(feature_frame):
    """Return continuous, categorical and binary columns for the transformer."""
    absent_categorical = set(CATEGORICAL_COLUMNS) - set(feature_frame.columns)
    absent_binary = set(BINARY_COLUMNS) - set(feature_frame.columns)
    if absent_categorical or absent_binary:
        raise ValueError(
            "Required feature columns are missing: "
            f"{sorted(absent_categorical | absent_binary)}"
        )

    continuous_columns = [
        column
        for column in feature_frame.select_dtypes(include=np.number).columns
        if column not in BINARY_COLUMNS
    ]
    if not continuous_columns:
        raise ValueError("No numeric features are available to scale.")
    return continuous_columns


def make_preprocessor(feature_frame):
    """Fit numeric scaling and categorical encoding inside each model pipeline."""
    continuous_columns = get_feature_groups(feature_frame)
    return ColumnTransformer(
        transformers=[
            ("continuous", StandardScaler(), continuous_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            ("binary", "passthrough", BINARY_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_models():
    """Create the three requested beginner-friendly classification models."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
    }


def make_pipeline(feature_frame, estimator):
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(feature_frame)),
            ("classifier", estimator),
        ]
    )


def calculate_metrics(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1_score": f1_score(actual, predicted, zero_division=0),
    }


def markdown_table(frame, include_index=False):
    """Format a small pandas table as Markdown without extra dependencies."""
    display = frame.reset_index() if include_index else frame.copy()
    display = display.fillna("")
    headers = [str(column) for column in display.columns]
    rows = [[str(value) for value in row] for row in display.itertuples(index=False, name=None)]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def save_class_distribution(train_target, test_target):
    counts = pd.DataFrame(
        {
            "Training": train_target.value_counts().reindex([0, 1], fill_value=0),
            "Test": test_target.value_counts().reindex([0, 1], fill_value=0),
        }
    )
    counts.index = CLASS_NAMES
    counts.index.name = "class"
    counts.to_csv(RESULTS_DIR / "class_counts.csv")

    axis = counts.plot(kind="bar", figsize=(7, 4), color=["#3274a1", "#e1812c"])
    axis.set_title("Normal and attack records")
    axis.set_xlabel("Class")
    axis.set_ylabel("Number of records")
    axis.tick_params(axis="x", rotation=0)
    axis.legend(title="Dataset")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=150)
    plt.close()


def save_validation_plot(validation_results):
    metric_names = ["accuracy", "precision", "recall", "f1_score"]
    axis = validation_results.set_index("model")[metric_names].plot(
        kind="bar", figsize=(10, 5), ylim=(0, 1), rot=0
    )
    axis.set_title("Validation metrics by model")
    axis.set_ylabel("Score")
    axis.set_xlabel("")
    axis.legend(title="Metric", loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "validation_model_comparison.png", dpi=150)
    plt.close()


def save_confusion_matrix_plot(matrix):
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted class",
        ylabel="Actual class",
        title="Final test confusion matrix",
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                format(matrix[row, column], ","),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / "test_confusion_matrix.png", dpi=150)
    plt.close(figure)


def create_project_bundle():
    """Package the source, supplied data, notebook and generated results."""
    bundle_path = ROOT / "project_bundle.zip"
    project_files = [
        ROOT / "main.py",
        ROOT / "network_intrusion_detection.ipynb",
        ROOT / "README.md",
        ROOT / "requirements.txt",
        TRAIN_FILE,
        TEST_FILE,
    ]
    project_files.extend(sorted(RESULTS_DIR.iterdir()))
    with ZipFile(bundle_path, "w", compression=ZIP_DEFLATED) as bundle:
        for path in project_files:
            if path.is_file():
                bundle.write(path, path.relative_to(ROOT))
    print(f"Project ZIP created: {bundle_path}")


def write_project_report(
    train,
    test,
    validation_results,
    best_model_name,
    test_metrics,
    matrix,
    sample_actual,
    sample_predicted,
    unknown_counts,
):
    """Write a report using values measured during this run."""
    validation_table = validation_results.copy()
    for metric in ["accuracy", "precision", "recall", "f1_score"]:
        validation_table[metric] = validation_table[metric].map(lambda value: f"{value:.4f}")
    validation_table = markdown_table(validation_table)
    matrix_table = pd.DataFrame(
        matrix,
        index=[f"Actual {name}" for name in CLASS_NAMES],
        columns=[f"Predicted {name}" for name in CLASS_NAMES],
    )
    matrix_table = markdown_table(matrix_table, include_index=True)
    metrics_frame = pd.DataFrame(
        [{key: value for key, value in test_metrics.items() if key != "model"}],
        index=["Test"],
    )
    metrics_frame = metrics_frame.round(4).astype(str)
    metrics_table = markdown_table(metrics_frame, include_index=True)
    unknown_summary = ", ".join(
        f"{column}: {count}" for column, count in unknown_counts.items()
    )
    report = f"""# Project Report: Network Intrusion Detection using Machine Learning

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
Run `python main.py` from this project directory. Training rows: **{len(train):,}**; test rows: **{len(test):,}**.

### Validation comparison
{validation_table}

Selected model by validation F1: **{best_model_name}**

### Final test metrics
{metrics_table}

### Final test confusion matrix
Rows are actual classes; columns are predicted classes.

{matrix_table}

### Sample prediction
First test row: actual class **{CLASS_NAMES[sample_actual]}**, predicted class **{CLASS_NAMES[sample_predicted]}**.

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
Test categories not observed while fitting the final preprocessor: {unknown_summary}.

## Outputs
- `best_model_pipeline.joblib`: fitted encoding, scaling, and selected classifier as one reusable pipeline.
- `validation_results.csv` and `test_metrics.csv`: result tables.
- `class_counts.csv`: target distribution.
- `class_distribution.png`, `validation_model_comparison.png`, and `test_confusion_matrix.png`: graphs.

## Limitations
This is binary classification, so attack subtypes are combined. The held-out NSL-KDD test set includes attack types/categories that may be absent from training; unknown categorical values are handled, but novel real-world traffic patterns can still reduce performance. Accuracy can hide missed attacks when classes are imbalanced, so precision, recall and F1 are also reported. Benchmark results do not guarantee performance on live networks.

## Conclusion
The model was selected using training-derived validation data and evaluated on the independent test CSV. The measured test scores above describe this run only. The saved pipeline can transform raw feature rows consistently at prediction time.
"""
    (RESULTS_DIR / "project_report.md").write_text(report, encoding="utf-8")


def run_project():
    RESULTS_DIR.mkdir(exist_ok=True)
    train_raw, test_raw = load_data()
    show_data_audit(train_raw, test_raw)

    y_train = make_target(train_raw[TARGET_COLUMN], "Training")
    y_test = make_target(test_raw[TARGET_COLUMN], "Test")
    X_train = remove_leakage_and_metadata(train_raw, "Training")
    X_test = remove_leakage_and_metadata(test_raw, "Test")
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and test feature columns do not match.")
    if TARGET_COLUMN in X_train.columns or TARGET_COLUMN in X_test.columns:
        raise AssertionError("The target label must not appear in model inputs.")
    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing feature values must be addressed before model training.")

    continuous_columns = get_feature_groups(X_train)
    print(f"\nContinuous numeric columns scaled: {len(continuous_columns)}")
    print(f"Binary indicator columns passed through: {len(BINARY_COLUMNS)}")
    print(f"Categorical columns one-hot encoded: {CATEGORICAL_COLUMNS}")

    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train,
    )

    validation_rows = []
    for model_name, estimator in make_models().items():
        model_pipeline = make_pipeline(X_fit, estimator)
        model_pipeline.fit(X_fit, y_fit)
        predictions = model_pipeline.predict(X_validation)
        validation_rows.append(
            {"model": model_name, **calculate_metrics(y_validation, predictions)}
        )

    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["f1_score", "recall", "accuracy"], ascending=False
    )
    validation_results.to_csv(RESULTS_DIR / "validation_results.csv", index=False)
    print("\nValidation results:")
    print(validation_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    best_model_name = validation_results.iloc[0]["model"]
    print(f"\nSelected using validation F1: {best_model_name}")
    best_estimator = make_models()[best_model_name]
    best_pipeline = make_pipeline(X_train, best_estimator)
    best_pipeline.fit(X_train, y_train)

    # The test set is first used for scoring after model selection and final fitting.
    test_predictions = best_pipeline.predict(X_test)
    test_metrics = calculate_metrics(y_test, test_predictions)
    test_metrics["model"] = best_model_name
    pd.DataFrame([test_metrics]).to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])
    pd.DataFrame(
        matrix,
        index=[f"actual_{name}" for name in CLASS_NAMES],
        columns=[f"predicted_{name}" for name in CLASS_NAMES],
    ).to_csv(RESULTS_DIR / "test_confusion_matrix.csv")
    print("\nFinal test metrics:")
    for metric in ["accuracy", "precision", "recall", "f1_score"]:
        print(f"{metric}: {test_metrics[metric]:.4f}")
    print("Final test confusion matrix (rows=actual, columns=predicted):")
    print(matrix)

    preprocessor = best_pipeline.named_steps["preprocessor"]
    transformed_train = preprocessor.transform(X_train)
    transformed_test = preprocessor.transform(X_test)
    transformed_columns = preprocessor.get_feature_names_out()
    assert transformed_train.shape[1] == transformed_test.shape[1]
    assert len(transformed_columns) == transformed_train.shape[1]
    assert TARGET_COLUMN not in X_train.columns and TARGET_COLUMN not in X_test.columns

    unknown_counts = {}
    fitted_encoder = preprocessor.named_transformers_["categorical"]
    for index, column in enumerate(CATEGORICAL_COLUMNS):
        known_values = set(fitted_encoder.categories_[index])
        unknown_counts[column] = len(set(X_test[column]) - known_values)

    unknown_example = X_test.iloc[[0]].copy()
    unknown_example.loc[:, CATEGORICAL_COLUMNS] = "__new_category__"
    unknown_transformed = preprocessor.transform(unknown_example)
    assert unknown_transformed.shape[1] == len(transformed_columns)
    print(
        "\nChecks passed: train/test transformed columns match; target excluded; "
        "unseen values in all categorical columns transformed without error."
    )
    print(f"Unseen test category counts: {unknown_counts}")
    print(f"Sample prediction: actual={y_test.iloc[0]}, predicted={test_predictions[0]}")

    joblib.dump(best_pipeline, RESULTS_DIR / "best_model_pipeline.joblib")
    save_class_distribution(y_train, y_test)
    save_validation_plot(validation_results)
    save_confusion_matrix_plot(matrix)
    write_project_report(
        train_raw,
        test_raw,
        validation_results,
        best_model_name,
        test_metrics,
        matrix,
        int(y_test.iloc[0]),
        int(test_predictions[0]),
        unknown_counts,
    )
    print(f"\nAll tables, graphs, model and report saved in: {RESULTS_DIR}")
    create_project_bundle()


if __name__ == "__main__":
    run_project()
