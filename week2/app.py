"""Streamlit dashboard for NSL-KDD binary intrusion detection."""

from io import BytesIO
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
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


PROJECT_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_DIR / "nslkdd_train.csv"
TEST_PATH = PROJECT_DIR / "nslkdd_test.csv"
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
DROP_COLUMNS = ["label", "difficulty", "num_outbound_cmds"]
CLASS_NAMES = ["normal", "attack"]


@st.cache_data(show_spinner=False)
def load_data(train_path, test_path, train_modified, test_modified):
    """Read the input CSVs and check their columns."""
    del train_modified, test_modified
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if TARGET_COLUMN not in train.columns or TARGET_COLUMN not in test.columns:
        raise ValueError("Both input files must contain a 'label' column.")
    if set(train.columns) != set(test.columns):
        raise ValueError("Training and test files must have matching columns.")
    return train, test[train.columns]


def make_target(labels, dataset_name):
    """Map the normal label to 0 and attack labels to 1."""
    cleaned = labels.astype("string").str.strip().str.lower()
    if cleaned.isna().any() or (cleaned == "").any():
        raise ValueError(f"{dataset_name} contains missing or empty labels.")
    if "normal" not in set(cleaned):
        raise ValueError(f"{dataset_name} does not contain the normal class.")
    return (cleaned != "normal").astype("int64")


def calculate_metrics(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1_score": f1_score(actual, predicted, zero_division=0),
    }


def make_pipeline(numeric_columns, estimator):
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            ("binary", "passthrough", BINARY_COLUMNS),
        ],
        remainder="drop",
    )
    return Pipeline(
        [("preprocessor", preprocessor), ("classifier", estimator)]
    )


@st.cache_resource(show_spinner=False)
def train_and_evaluate(train_path, test_path, train_modified, test_modified):
    """Select a model on validation data, then evaluate once on the test data."""
    train, test = load_data(
        train_path, test_path, train_modified, test_modified
    )
    audit = {}
    for name, frame in [("Training", train), ("Test", test)]:
        audit[name] = {
            "shape": frame.shape,
            "types": frame.dtypes.astype(str),
            "missing": int(frame.isna().sum().sum()),
            "duplicates": int(frame.duplicated().sum()),
            "label_counts": frame[TARGET_COLUMN].value_counts(),
        }

    y_train = make_target(train[TARGET_COLUMN], "Training data")
    y_test = make_target(test[TARGET_COLUMN], "Test data")
    if not (train["num_outbound_cmds"] == 0).all():
        raise ValueError("Training num_outbound_cmds is not constant zero.")
    if not (test["num_outbound_cmds"] == 0).all():
        raise ValueError("Test num_outbound_cmds is not constant zero.")

    X_train = train.drop(columns=DROP_COLUMNS)
    X_test = test.drop(columns=DROP_COLUMNS)
    identifier_columns = [
        column
        for column in X_train.columns
        if column.lower() in {"id", "record_id", "row_id", "connection_id"}
    ]
    if identifier_columns:
        X_train = X_train.drop(columns=identifier_columns)
        X_test = X_test.drop(columns=identifier_columns)
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and test feature columns do not match.")
    if TARGET_COLUMN in X_train.columns or TARGET_COLUMN in X_test.columns:
        raise AssertionError("The target label must not be included as an input.")
    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("Missing feature values must be addressed before training.")

    absent_columns = (
        set(CATEGORICAL_COLUMNS) | set(BINARY_COLUMNS)
    ) - set(X_train.columns)
    if absent_columns:
        raise ValueError(f"Required feature columns are missing: {sorted(absent_columns)}")
    numeric_columns = [
        column
        for column in X_train.select_dtypes(include=np.number).columns
        if column not in BINARY_COLUMNS
    ]
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train,
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
    }
    validation_rows = []
    for name, estimator in models.items():
        candidate = make_pipeline(numeric_columns, estimator)
        candidate.fit(X_fit, y_fit)
        predicted = candidate.predict(X_validation)
        validation_rows.append(
            {"model": name, **calculate_metrics(y_validation, predicted)}
        )
    validation_results = pd.DataFrame(validation_rows).sort_values(
        ["f1_score", "recall", "accuracy"], ascending=False
    )

    best_name = validation_results.iloc[0]["model"]
    best_pipeline = make_pipeline(numeric_columns, models[best_name])
    best_pipeline.fit(X_train, y_train)
    test_predictions = best_pipeline.predict(X_test)
    test_metrics = calculate_metrics(y_test, test_predictions)
    matrix = confusion_matrix(y_test, test_predictions, labels=[0, 1])

    fitted_preprocessor = best_pipeline.named_steps["preprocessor"]
    transformed_train = fitted_preprocessor.transform(X_train)
    transformed_test = fitted_preprocessor.transform(X_test)
    feature_names = fitted_preprocessor.get_feature_names_out()
    assert transformed_train.shape[1] == transformed_test.shape[1]
    assert transformed_train.shape[1] == len(feature_names)
    unknown_example = X_test.iloc[[0]].copy()
    unknown_example.loc[:, CATEGORICAL_COLUMNS] = "__unseen_category__"
    fitted_preprocessor.transform(unknown_example)

    encoder = fitted_preprocessor.named_transformers_["categorical"]
    unknown_counts = {
        column: len(
            set(X_test[column]) - set(encoder.categories_[index])
        )
        for index, column in enumerate(CATEGORICAL_COLUMNS)
    }
    return {
        "audit": audit,
        "train_target_counts": y_train.value_counts().sort_index(),
        "test_target_counts": y_test.value_counts().sort_index(),
        "validation_results": validation_results,
        "best_name": best_name,
        "test_metrics": test_metrics,
        "confusion_matrix": matrix,
        "unknown_counts": unknown_counts,
        "sample_actual": int(y_test.iloc[0]),
        "sample_prediction": int(test_predictions[0]),
        "pipeline": best_pipeline,
    }


st.set_page_config(
    page_title="Network Intrusion Detection",
    layout="wide",
)
st.title("Network Intrusion Detection using Machine Learning")
st.write(
    "Classify NSL-KDD connections as normal (0) or attack (1). "
    "Model selection uses a validation split from training data; "
    "the test data is reserved for final evaluation."
)
st.caption(
    "Dropped inputs: label (the answer), difficulty (benchmark metadata), "
    "and num_outbound_cmds (constant zero)."
)

missing_files = [path.name for path in [TRAIN_PATH, TEST_PATH] if not path.exists()]
if missing_files:
    st.error(
        "Place the NSL-KDD CSV files beside app.py. Missing: "
        + ", ".join(missing_files)
    )
    st.stop()

train_modified = TRAIN_PATH.stat().st_mtime
test_modified = TEST_PATH.stat().st_mtime
with st.spinner("Training models and evaluating the selected model..."):
    results = train_and_evaluate(
        str(TRAIN_PATH),
        str(TEST_PATH),
        train_modified,
        test_modified,
    )

st.header("Data audit")
audit_columns = st.columns(2)
for column, name in zip(audit_columns, ["Training", "Test"]):
    summary = results["audit"][name]
    with column:
        st.subheader(name)
        st.write(f"Shape: {summary['shape'][0]:,} rows x {summary['shape'][1]} columns")
        st.write(f"Missing values: {summary['missing']}")
        st.write(f"Duplicate rows: {summary['duplicates']}")
        with st.expander(f"{name} data types"):
            st.dataframe(
                summary["types"].rename("type").rename_axis("column").to_frame(),
                width="stretch",
            )
        with st.expander(f"{name} original label counts"):
            st.dataframe(
                summary["label_counts"].rename("records").rename_axis("label"),
                width="stretch",
            )

st.subheader("Binary target counts")
target_counts = pd.DataFrame(
    {
        "Training": results["train_target_counts"],
        "Test": results["test_target_counts"],
    }
)
target_counts.index = CLASS_NAMES
target_counts.index.name = "class"
st.bar_chart(target_counts)

st.header("Validation model comparison")
st.dataframe(
    results["validation_results"].style.format(
        {name: "{:.4f}" for name in ["accuracy", "precision", "recall", "f1_score"]}
    ),
    width="stretch",
    hide_index=True,
)
st.success(f"Selected model by validation F1: {results['best_name']}")

st.header("Final test results")
metric_columns = st.columns(4)
for column, metric in zip(
    metric_columns, ["accuracy", "precision", "recall", "f1_score"]
):
    column.metric(metric.replace("_", " ").title(), f"{results['test_metrics'][metric]:.4f}")
if results["test_metrics"]["recall"] < 0.8:
    st.warning(
        "Test recall is below 0.80: some attacks are missed. Review the confusion "
        "matrix and do not treat this benchmark model as a production detector."
    )

matrix = results["confusion_matrix"]
matrix_frame = pd.DataFrame(
    matrix,
    index=["Actual normal", "Actual attack"],
    columns=["Predicted normal", "Predicted attack"],
)
st.subheader("Confusion matrix")
st.dataframe(matrix_frame, width="stretch")
figure, axis = plt.subplots(figsize=(5, 4))
image = axis.imshow(matrix, cmap="Blues")
axis.set(
    xticks=[0, 1],
    yticks=[0, 1],
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    xlabel="Predicted class",
    ylabel="Actual class",
)
axis.set_title("Final test confusion matrix")
for row in range(2):
    for column in range(2):
        axis.text(
            column,
            row,
            f"{matrix[row, column]:,}",
            ha="center",
            va="center",
        )
figure.colorbar(image, ax=axis)
figure.tight_layout()
st.pyplot(figure)
plt.close(figure)

st.subheader("Checks and sample prediction")
st.write("Unseen test category counts:", results["unknown_counts"])
st.write(
    "Synthetic unseen values in protocol_type, service, and flag were "
    "transformed without errors."
)
st.write(
    "First test record: actual **{}**, predicted **{}**.".format(
        CLASS_NAMES[results["sample_actual"]],
        CLASS_NAMES[results["sample_prediction"]],
    )
)

model_file = BytesIO()
joblib.dump(results["pipeline"], model_file)
st.download_button(
    "Download fitted preprocessing + model pipeline",
    data=model_file.getvalue(),
    file_name="best_model_pipeline.joblib",
    mime="application/octet-stream",
)
