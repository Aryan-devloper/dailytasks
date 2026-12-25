from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def inject_styles():
    st.markdown(
        """
        <style>
        :root {
            --ink: #e8f1fb;
            --muted: #91a4bb;
            --panel: #111d2c;
            --line: rgba(159, 184, 211, 0.14);
            --accent: #52d6c7;
        }

        .stApp {
            background:
                radial-gradient(ellipse at 82% 0%, rgba(32, 113, 127, 0.18), transparent 34%),
                #0a111b;
            color: var(--ink);
            font-family: 'Segoe UI', sans-serif;
        }
        .block-container { max-width: 1440px; padding-top: 2rem; padding-bottom: 3rem; }
        h1, h2, h3 { font-family: 'Segoe UI', sans-serif; letter-spacing: -0.035em; color: var(--ink); }
        p, label, [data-testid="stCaptionContainer"] { color: #b6c4d4; }
        [data-testid="stSidebar"] {
            background: #0d1724;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(20, 36, 53, 0.95), rgba(15, 27, 41, 0.95));
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 18px 20px;
        }
        [data-testid="stMetricLabel"] { color: var(--muted); font-size: 0.86rem; }
        [data-testid="stMetricValue"] { color: var(--ink); font-family: 'Segoe UI', sans-serif; }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid var(--line);
            border-radius: 12px;
            overflow: hidden;
        }
        [data-testid="stExpander"] {
            background: rgba(17, 29, 44, 0.72);
            border: 1px solid var(--line);
            border-radius: 12px;
        }
        .stButton > button, .stDownloadButton > button {
            border: 1px solid rgba(82, 214, 199, 0.35);
            border-radius: 10px;
            background: linear-gradient(135deg, #1d827f, #176b79);
            color: white;
            font-weight: 600;
            min-height: 2.7rem;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--accent);
            color: white;
            background: #207d83;
        }
        div[data-baseweb="select"] > div, [data-testid="stFileUploader"] section {
            background: #111d2c;
            border-color: var(--line);
            border-radius: 10px;
        }
        .brand-lockup { padding: 0.15rem 0 1.2rem; }
        .brand-mark {
            display: inline-flex; align-items: center; justify-content: center;
            width: 42px; height: 42px; margin-bottom: 0.8rem;
            border: 1px solid rgba(82, 214, 199, 0.35); border-radius: 13px;
            background: rgba(82, 214, 199, 0.1); color: var(--accent); font-size: 1.3rem;
        }
        .brand-name { color: var(--ink); font: 700 1.03rem 'Segoe UI', sans-serif; }
        .brand-subtitle { margin-top: 0.25rem; color: var(--muted); font-size: 0.78rem; }
        .topbar {
            display: flex; align-items: center; justify-content: space-between;
            margin-bottom: 1.8rem; padding-bottom: 1rem; border-bottom: 1px solid var(--line);
        }
        .topbar-label { color: #94a8be; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.14em; }
        .ready-pill {
            padding: 0.38rem 0.7rem; border: 1px solid rgba(82, 214, 199, 0.25);
            border-radius: 99px; background: rgba(82, 214, 199, 0.08);
            color: #7ce4d8; font-size: 0.75rem; font-weight: 700;
        }
        .hero {
            position: relative; overflow: hidden; padding: 2rem 2.1rem; margin-bottom: 1.5rem;
            border: 1px solid rgba(82, 214, 199, 0.2); border-radius: 20px;
            background: linear-gradient(115deg, rgba(17, 39, 55, 0.98), rgba(15, 28, 43, 0.96) 62%, rgba(19, 62, 70, 0.8));
        }
        .hero:after {
            position: absolute; content: ''; width: 210px; height: 210px; right: 6%; top: -95px;
            border: 1px solid rgba(82, 214, 199, 0.2); border-radius: 50%;
            box-shadow: 0 0 0 28px rgba(82, 214, 199, 0.035), 0 0 0 58px rgba(82, 214, 199, 0.025);
        }
        .eyebrow { color: var(--accent); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.16em; text-transform: uppercase; }
        .hero h1 { margin: 0.55rem 0 0.5rem; font-size: clamp(2rem, 4vw, 3.1rem); }
        .hero-copy { max-width: 680px; color: #aebfd0; font-size: 1rem; line-height: 1.65; }
        .section-kicker { margin: 1.7rem 0 0.8rem; color: var(--muted); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.13em; text-transform: uppercase; }
        .workflow-card {
            min-height: 145px; padding: 1.1rem 1.2rem; border: 1px solid var(--line);
            border-radius: 15px; background: rgba(17, 29, 44, 0.78);
        }
        .workflow-number { color: var(--accent); font: 700 0.8rem 'Segoe UI', sans-serif; }
        .workflow-title { margin: 0.55rem 0 0.35rem; color: var(--ink); font-weight: 700; }
        .workflow-copy { color: var(--muted); font-size: 0.85rem; line-height: 1.5; }
        hr { border-color: var(--line); }
        </style>
        """,
        unsafe_allow_html=True
    )


@st.cache_resource
def load_models():
    preprocessor = joblib.load(PROJECT_ROOT / "models" / "nsl_kdd_preprocessor.joblib")
    model = joblib.load(PROJECT_ROOT / "models" / "nsl_kdd_best_model.joblib")
    return preprocessor, model


def main():
    st.set_page_config(
        page_title="Cybersecurity Assistant",
        page_icon="🛡️",
        layout="wide"
    )
    inject_styles()

    model_path = PROJECT_ROOT / "models" / "nsl_kdd_best_model.joblib"
    preprocessor_path = PROJECT_ROOT / "models" / "nsl_kdd_preprocessor.joblib"

    if not model_path.exists() or not preprocessor_path.exists():
        st.error("Run notebooks 02 and 03 first to create the model files.")
        st.stop()

    preprocessor, model = load_models()
    feature_names = list(preprocessor.feature_names_in_)
    number_features = list(preprocessor.transformers_[0][2])

    st.sidebar.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">⌁</div>
            <div class="brand-name">Sentinel AI</div>
            <div class="brand-subtitle">Explainable Cybersecurity</div>
        </div>
        """,
        unsafe_allow_html=True
    )
    st.sidebar.caption("WORKSPACE")
    page = st.sidebar.selectbox(
        "Navigate",
        [
            "Home Dashboard",
            "Threat Detection",
            "XAI Explanation",
            "AI Cybersecurity Assistant",
            "Attack Analysis",
            "About Project"
        ]
    )

    uploaded_file = st.sidebar.file_uploader(
        "Upload network traffic CSV",
        type=["csv"]
    )

    st.markdown(
        """
        <div class="topbar">
            <div class="topbar-label">NETWORK INTELLIGENCE WORKSPACE</div>
            <div class="ready-pill">● &nbsp; MODEL READY</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if page == "Home Dashboard":
        st.markdown(
            """
            <section class="hero">
                <div class="eyebrow">NSL-KDD · Explainable AI</div>
                <h1>See the signal.<br>Understand the threat.</h1>
                <div class="hero-copy">
                    Classify network traffic, explore why a model flagged a record,
                    and consult your cybersecurity knowledge base — all in one workspace.
                </div>
            </section>
            """,
            unsafe_allow_html=True
        )
        first_column, second_column, third_column = st.columns(3)
        first_column.metric("Network features", len(feature_names))
        second_column.metric("Attack categories", len(model.classes_))
        third_column.metric("Selected model", type(model).__name__)

        st.markdown('<div class="section-kicker">Your analysis workflow</div>', unsafe_allow_html=True)
        workflow_columns = st.columns(3)
        workflow_items = [
            ("01", "Detect", "Upload an NSL-KDD feature CSV and classify traffic records."),
            ("02", "Explain", "Inspect global importance and per-record SHAP and LIME insights."),
            ("03", "Investigate", "Ask the local assistant for context grounded in your knowledge base.")
        ]
        for column, (number, title, description) in zip(workflow_columns, workflow_items):
            column.markdown(
                f"""
                <div class="workflow-card">
                    <div class="workflow-number">{number} / WORKFLOW</div>
                    <div class="workflow-title">{title}</div>
                    <div class="workflow-copy">{description}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown('<div class="section-kicker">Dataset at a glance</div>', unsafe_allow_html=True)
        chart_columns = st.columns(2)
        attack_chart = Path("reports/nsl_kdd_attack_category_counts.png")
        protocol_chart = Path("reports/nsl_kdd_protocol_counts.png")
        if attack_chart.exists():
            chart_columns[0].image(str(attack_chart), width="stretch")
        if protocol_chart.exists():
            chart_columns[1].image(str(protocol_chart), width="stretch")
        st.caption(
            "The charts summarize the NSL-KDD dataset. Model predictions are indicators for investigation, "
            "not proof of an incident."
        )

    elif page == "Threat Detection":
        st.header("Threat Detection")
        st.caption("Upload traffic records to classify them with the trained NSL-KDD model.")

        with st.expander("Required CSV columns"):
            st.write(feature_names)
            st.write("The CSV must include all 41 network features. Extra columns are ignored by the model.")

        if uploaded_file is None:
            st.info("Upload a network traffic CSV from the sidebar to begin.")
        else:
            uploaded_file.seek(0)
            traffic_data = pd.read_csv(uploaded_file)
            missing_features = [
                feature for feature in feature_names
                if feature not in traffic_data.columns
            ]

            if missing_features:
                st.error("CSV is missing required columns: " + ", ".join(missing_features))
            elif traffic_data.empty:
                st.error("The uploaded CSV has no rows.")
            else:
                traffic_data[number_features] = traffic_data[number_features].apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if traffic_data[feature_names].isna().any().any():
                    st.error("The required features contain missing or non-numeric values. Please fix the CSV and upload it again.")
                else:
                    prepared_data = preprocessor.transform(traffic_data[feature_names])
                    predictions = model.predict(prepared_data)

                    prediction_data = traffic_data.copy()
                    prediction_data["predicted_category"] = predictions

                    st.session_state["traffic_data"] = traffic_data[feature_names].copy()
                    st.session_state["predictions"] = predictions.tolist()

                    threat_count = int((predictions != "Normal").sum())
                    first_column, second_column = st.columns(2)
                    first_column.metric("Traffic records", len(predictions))
                    second_column.metric("Predicted attacks", threat_count)

                    st.subheader("Prediction results")
                    st.dataframe(prediction_data.head(100), width="stretch")

                    csv_file = prediction_data.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download prediction results",
                        data=csv_file,
                        file_name="network_traffic_predictions.csv",
                        mime="text/csv"
                    )

    elif page == "XAI Explanation":
        st.header("XAI Explanation")
        st.caption("Understand the strongest signals behind a selected prediction.")

        if "traffic_data" not in st.session_state:
            st.info("Upload a CSV and run Threat Detection first.")
        else:
            import matplotlib.pyplot as plt
            import shap
            from lime.lime_tabular import LimeTabularExplainer

            traffic_data = st.session_state["traffic_data"]
            predictions = st.session_state["predictions"]
            row_number = st.number_input(
                "Choose a traffic row",
                min_value=0,
                max_value=len(traffic_data) - 1,
                value=0,
                step=1
            )
            row_data = traffic_data.iloc[[int(row_number)]]
            prepared_row = preprocessor.transform(row_data[feature_names])
            prediction = predictions[int(row_number)]

            st.write("Predicted category:", prediction)

            prepared_feature_names = list(preprocessor.get_feature_names_out())
            importance_data = pd.DataFrame({
                "Feature": prepared_feature_names,
                "Importance": model.feature_importances_
            })
            top_importance = importance_data.sort_values(
                "Importance",
                ascending=False
            ).head(10)

            st.subheader("Most important model features")
            st.bar_chart(top_importance.set_index("Feature")["Importance"])

            shap_explainer = shap.TreeExplainer(
                model,
                feature_names=prepared_feature_names
            )
            shap_values = shap_explainer(prepared_row)
            class_number = list(model.classes_).index(prediction)
            local_shap_values = shap_values[0, :, class_number]

            shap_data = pd.DataFrame({
                "Feature": prepared_feature_names,
                "SHAP value": local_shap_values.values
            })
            shap_data["Absolute value"] = shap_data["SHAP value"].abs()
            top_shap = shap_data.sort_values(
                "Absolute value",
                ascending=False
            ).head(10)

            st.subheader("SHAP explanation for this prediction")
            st.dataframe(top_shap, width="stretch")
            shap.plots.waterfall(local_shap_values, max_display=10, show=False)
            st.pyplot(plt.gcf())
            plt.close()

            st.subheader("LIME explanation for this prediction")
            training_columns = feature_names + ["label", "difficulty_level"]
            training_sample = pd.read_csv(
                "datasets/raw/NSL_KDD/KDDTrain+.txt",
                header=None,
                names=training_columns,
                nrows=100
            )
            prepared_training_sample = preprocessor.transform(
                training_sample[feature_names]
            )
            lime_explainer = LimeTabularExplainer(
                training_data=prepared_training_sample,
                feature_names=prepared_feature_names,
                class_names=list(model.classes_),
                mode="classification",
                discretize_continuous=True
            )
            lime_result = lime_explainer.explain_instance(
                prepared_row[0],
                model.predict_proba,
                num_features=10
            )
            st.dataframe(
                pd.DataFrame(lime_result.as_list(), columns=["Feature", "Contribution"]),
                width="stretch"
            )

            st.subheader("AI threat report using retrieved knowledge")
            if st.button("Generate threat report"):
                top_feature_names = ", ".join(top_shap["Feature"].head(5))
                question = (
                    "The model classified network traffic as "
                    + prediction
                    + ". The strongest SHAP features are "
                    + top_feature_names
                    + ". Explain this category and suggest safe defensive steps using the knowledge base."
                )
                index_path = Path("models/cybersecurity_knowledge.index")
                chunks_path = Path("models/cybersecurity_chunks.json")

                if not index_path.exists() or not chunks_path.exists():
                    st.error("Run notebook 05 first to build the cybersecurity knowledge base.")
                else:
                    from src.rag_assistant import answer_question

                    answer, sources = answer_question(question)
                    st.write(answer)
                    st.write("Retrieved knowledge:")
                    for source in sources:
                        with st.expander(source["source"]):
                            st.write(source["text"])
                            st.write("Similarity:", round(source["score"], 3))

    elif page == "AI Cybersecurity Assistant":
        st.header("AI Cybersecurity Assistant")
        st.caption("Ask a question and review the reference passages used to answer it.")
        question = st.text_input("Ask a cybersecurity question")

        if st.button("Ask assistant"):
            index_path = Path("models/cybersecurity_knowledge.index")
            chunks_path = Path("models/cybersecurity_chunks.json")

            if not question.strip():
                st.error("Enter a question first.")
            elif not index_path.exists() or not chunks_path.exists():
                st.error("Run notebook 05 first to build the cybersecurity knowledge base.")
            else:
                from src.rag_assistant import answer_question

                answer, sources = answer_question(question)
                st.subheader("Answer")
                st.write(answer)
                st.subheader("Retrieved knowledge")

                for source in sources:
                    with st.expander(source["source"]):
                        st.write(source["text"])
                        st.write("Similarity:", round(source["score"], 3))

    elif page == "Attack Analysis":
        st.header("Attack Analysis")
        st.caption("Review the distribution of predicted categories in your latest upload.")

        if "predictions" not in st.session_state:
            st.info("Upload a CSV and run Threat Detection first.")
        else:
            category_counts = pd.Series(
                st.session_state["predictions"],
                name="Predicted traffic"
            ).value_counts()
            st.bar_chart(category_counts)
            st.write("Predicted records by category:")
            st.dataframe(
                category_counts.rename("Records").reset_index(),
                width="stretch"
            )

    elif page == "About Project":
        st.header("About Project")
        st.caption("A local, explainable network-threat analysis research project.")
        st.write(
            "This beginner-friendly project combines the NSL-KDD dataset, "
            "machine learning, SHAP, LIME, FAISS retrieval, and a local language model."
        )
        st.write(
            "Predictions and explanations are research aids, not proof of an attack. "
            "Investigate alerts using additional network and host evidence."
        )


if __name__ == "__main__":
    main()
