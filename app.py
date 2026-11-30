
import streamlit as st
import requests
import pandas as pd
from pathlib import Path

from src.explain_customer import explain_customer

from src.model_monitoring import (
    get_monitoring_data,
    get_monitoring_summary,
    get_risk_distribution,
    get_prediction_trend
)

from src.drift_detection import (
    load_baseline_data,
    load_current_data,
    detect_data_drift,
    get_drift_summary,
    MINIMUM_SAMPLE_SIZE
)

from src.performance_monitoring import calculate_performance_metrics

from src.holdout_evaluation import evaluate_holdout_model

from src.customer_report import generate_customer_pdf_report


# ==================================================
# CONFIGURATION
# ==================================================

API_URL = "http://127.0.0.1:8000"

BASE_DIR = Path(__file__).resolve().parent
REPORT_PATH = BASE_DIR / "reports" / "fairness_metrics.csv"
FIGURES_DIR = BASE_DIR / "reports" / "figures"


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Risk Assessment System")

st.markdown(
    """
    Assess the probability of credit card default using a
    Machine Learning model.

    **Model:** Tuned Random Forest
    """
)

st.divider()


# ==================================================
# SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Customer Risk Prediction",
        "Prediction History",
        "Fairness Analysis",
        "Model Monitoring"
    ]
)


# ==================================================
# 1. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("Credit Risk Assessment Dashboard")

    st.write(
        "An overview of the credit risk prediction system "
        "and its machine learning model performance."
    )

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "30,000")
    col2.metric("Selected Model", "Random Forest")
    col3.metric("Model F1 Score", "53.92%")

    st.divider()

    st.subheader("Model Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "77.75%")
    col2.metric("Precision", "49.75%")
    col3.metric("Recall", "58.85%")

    col4, col5, col6 = st.columns(3)

    col4.metric("F1 Score", "53.92%")
    col5.metric("ROC-AUC", "77.23%")
    col6.metric("PR-AUC", "55.33%")

    st.divider()

    st.subheader("Model Evaluation Metrics")

    performance_data = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "PR-AUC"
        ],
        "Score": [
            0.7775,
            0.4975,
            0.5885,
            0.5392,
            0.7723,
            0.5533
        ]
    })

    st.bar_chart(
        performance_data,
        x="Metric",
        y="Score",
        width="stretch"
    )

    st.caption(
        "Performance measured on the held-out test dataset. "
        "Scores are not guarantees of future performance."
    )

    st.divider()

    st.subheader("About the Project")

    st.write(
        """
        This system predicts the probability of credit card default
        based on customer financial information and repayment history.

        **Machine Learning Model:** Tuned Random Forest

        **Dataset:** UCI Default of Credit Card Clients

        **Key Features:**
        - Customer financial information
        - Historical repayment status
        - Credit limit and bill amounts
        - Payment amounts
        - Engineered repayment behaviour features

        **Key Capabilities:**
        - Default probability prediction
        - Low, Medium and High risk categorization
        - Individual customer risk assessment
        - SHAP-based prediction explanations
        - Prediction history stored in PostgreSQL
        - Group-wise model fairness evaluation
        - Model prediction monitoring and analytics
        - Data drift detection using PSI
        - Held-out test dataset evaluation
        - Live model performance monitoring
        - Verified actual outcome management
        """
    )

    st.info(
        "Educational machine learning prototype only. "
        "It is not validated for real-world credit approval "
        "or lending decisions."
    )


# ==================================================
# 2. CUSTOMER RISK PREDICTION
# ==================================================

elif page == "Customer Risk Prediction":

    st.header("Customer Risk Prediction")

    st.write(
        "Enter customer financial information to assess default risk."
    )

    with st.form("customer_prediction_form"):

        st.subheader("1. Customer Information")

        col1, col2 = st.columns(2)

        with col1:
            limit_bal = st.number_input(
                "Credit Limit (NT$)",
                min_value=1.0,
                value=50000.0,
                step=10000.0
            )

        with col2:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=30
            )

        st.divider()

        st.subheader("2. Repayment History")

        col1, col2, col3 = st.columns(3)

        with col1:
            pay_0 = st.number_input("PAY_0", value=0, step=1)
            pay_2 = st.number_input("PAY_2", value=0, step=1)

        with col2:
            pay_3 = st.number_input("PAY_3", value=0, step=1)
            pay_4 = st.number_input("PAY_4", value=0, step=1)

        with col3:
            pay_5 = st.number_input("PAY_5", value=0, step=1)
            pay_6 = st.number_input("PAY_6", value=0, step=1)

        st.caption(
            "Enter the original repayment status codes from the dataset."
        )

        st.divider()

        st.subheader("3. Billing Amounts (NT$)")

        col1, col2, col3 = st.columns(3)

        with col1:
            bill_1 = st.number_input("BILL_AMT1", value=0.0)
            bill_2 = st.number_input("BILL_AMT2", value=0.0)

        with col2:
            bill_3 = st.number_input("BILL_AMT3", value=0.0)
            bill_4 = st.number_input("BILL_AMT4", value=0.0)

        with col3:
            bill_5 = st.number_input("BILL_AMT5", value=0.0)
            bill_6 = st.number_input("BILL_AMT6", value=0.0)

        st.divider()

        st.subheader("4. Previous Payment Amounts (NT$)")

        col1, col2, col3 = st.columns(3)

        with col1:
            pay_amt_1 = st.number_input("PAY_AMT1", value=0.0)
            pay_amt_2 = st.number_input("PAY_AMT2", value=0.0)

        with col2:
            pay_amt_3 = st.number_input("PAY_AMT3", value=0.0)
            pay_amt_4 = st.number_input("PAY_AMT4", value=0.0)

        with col3:
            pay_amt_5 = st.number_input("PAY_AMT5", value=0.0)
            pay_amt_6 = st.number_input("PAY_AMT6", value=0.0)

        st.divider()

        st.subheader("5. Customer Categories")

        col1, col2 = st.columns(2)

        with col1:
            education = st.selectbox(
                "Education",
                [
                    "Graduate School",
                    "University",
                    "High School",
                    "Other / Unknown"
                ]
            )

        with col2:
            marriage = st.selectbox(
                "Marriage Status",
                [
                    "Married",
                    "Single",
                    "Other / Unknown"
                ]
            )

        submitted = st.form_submit_button(
            "Predict Credit Risk",
            width="stretch"
        )

    if submitted:

        repayment_values = [
            pay_0, pay_2, pay_3,
            pay_4, pay_5, pay_6
        ]

        delayed_months_count = sum(
            value > 0 for value in repayment_values
        )

        max_delay = max(0, *repayment_values)

        avg_delay = sum(
            max(0, value) for value in repayment_values
        ) / 6

        customer_data = {
            "LIMIT_BAL": limit_bal,
            "AGE": age,
            "PAY_0": pay_0,
            "PAY_2": pay_2,
            "PAY_3": pay_3,
            "PAY_4": pay_4,
            "PAY_5": pay_5,
            "PAY_6": pay_6,
            "BILL_AMT1": bill_1,
            "BILL_AMT2": bill_2,
            "BILL_AMT3": bill_3,
            "BILL_AMT4": bill_4,
            "BILL_AMT5": bill_5,
            "BILL_AMT6": bill_6,
            "PAY_AMT1": pay_amt_1,
            "PAY_AMT2": pay_amt_2,
            "PAY_AMT3": pay_amt_3,
            "PAY_AMT4": pay_amt_4,
            "PAY_AMT5": pay_amt_5,
            "PAY_AMT6": pay_amt_6,
            "EDUCATION_CLEAN": education,
            "MARRIAGE_CLEAN": marriage,
            "DELAYED_MONTHS_COUNT": delayed_months_count,
            "MAX_DELAY": max_delay,
            "AVG_DELAY": avg_delay
        }

        try:

            response = requests.post(
                f"{API_URL}/predict",
                json=customer_data,
                timeout=30
            )

            if response.status_code == 200:

                result = response.json()

                probability = float(
                    result["default_probability"]
                )

                risk_category = result["risk_category"]
                predicted_class = result["predicted_class"]
                prediction_id = result["prediction_id"]

                st.success("Prediction generated successfully!")

                st.divider()

                st.subheader("Customer Risk Assessment")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Default Probability",
                    f"{probability:.2f}%"
                )

                col2.metric("Risk Category", risk_category)

                col3.metric("Predicted Class", predicted_class)

                st.divider()

                st.subheader("Default Probability Indicator")

                st.progress(
                    min(max(probability / 100, 0.0), 1.0)
                )

                st.caption(
                    f"Estimated probability of default: "
                    f"{probability:.2f}%"
                )

                st.subheader("Risk Assessment")

                if risk_category == "Low Risk":

                    st.success(
                        "Low Risk: The model estimates a "
                        "relatively lower probability of default."
                    )

                elif risk_category == "Medium Risk":

                    st.warning(
                        "Medium Risk: The model estimates a "
                        "moderate probability of default."
                    )

                else:

                    st.error(
                        "High Risk: The model estimates a "
                        "relatively higher probability of default."
                    )

                st.divider()

                st.write(f"**Prediction ID:** {prediction_id}")

                # Store SHAP explanation for the downloadable report
                shap_report_text = "SHAP explanation was not available."

                # SHAP Explainability

                st.divider()

                st.subheader(
                    "Why Did the Model Make This Prediction?"
                )

                st.write(
                    "SHAP explains how different customer features "
                    "influenced the model's prediction."
                )

                try:

                    with st.spinner(
                        "Generating SHAP explanation..."
                    ):

                        shap_result = explain_customer(customer_data)

                    st.subheader("Top Contributing Factors")

                    contributions = shap_result[
                        "feature_contributions"
                    ]

                    shap_report_text = contributions[
                        ["Feature", "SHAP Value"]
                    ].to_string(index=False)


                    display_contributions = contributions[
                        ["Feature", "SHAP Value"]
                    ].copy()

                    display_contributions["Impact"] = (
                        display_contributions["SHAP Value"].apply(
                            lambda value: (
                                "Increases default risk"
                                if value > 0
                                else "Decreases default risk"
                                if value < 0
                                else "No contribution"
                            )
                        )
                    )

                    st.dataframe(
                        display_contributions,
                        width="stretch",
                        hide_index=True
                    )

                    st.subheader(
                        "Individual Customer SHAP Explanation"
                    )

                    st.image(
                        shap_result["plot_path"],
                        width="stretch"
                    )

                    st.caption(
                        "Positive SHAP values push the model output "
                        "toward default. Negative values push it away "
                        "from default. These are model contributions, "
                        "not causal effects or percentage-point changes."
                    )

                except Exception as shap_error:

                    st.warning(
                        "Prediction was successful, but SHAP "
                        f"explanation could not be generated: {shap_error}"
                    )

                st.divider()
                # ------------------------------------------
                # DOWNLOAD CUSTOMER RISK ASSESSMENT REPORT
                # ------------------------------------------

                st.divider()

                st.subheader("Download Customer Risk Report")

                customer_report = f"""
CREDIT RISK PREDICTION AND ASSESSMENT SYSTEM
INDIVIDUAL CUSTOMER RISK ASSESSMENT REPORT
==================================================

1. PREDICTION INFORMATION

Prediction ID: {prediction_id}
Model: Tuned Random Forest
Predicted Class: {predicted_class}

2. RISK ASSESSMENT

Default Probability: {probability:.2f}%
Risk Category: {risk_category}

3. CUSTOMER INFORMATION

Credit Limit: NT$ {limit_bal:,.2f}
Age: {age}

Education: {education}
Marriage Status: {marriage}

4. REPAYMENT BEHAVIOUR

PAY_0: {pay_0}
PAY_2: {pay_2}
PAY_3: {pay_3}
PAY_4: {pay_4}
PAY_5: {pay_5}
PAY_6: {pay_6}

Delayed Months Count: {delayed_months_count}
Maximum Delay: {max_delay}
Average Delay: {avg_delay:.2f}

5. BILLING INFORMATION

BILL_AMT1: NT$ {bill_1:,.2f}
BILL_AMT2: NT$ {bill_2:,.2f}
BILL_AMT3: NT$ {bill_3:,.2f}
BILL_AMT4: NT$ {bill_4:,.2f}
BILL_AMT5: NT$ {bill_5:,.2f}
BILL_AMT6: NT$ {bill_6:,.2f}

6. PREVIOUS PAYMENT INFORMATION

PAY_AMT1: NT$ {pay_amt_1:,.2f}
PAY_AMT2: NT$ {pay_amt_2:,.2f}
PAY_AMT3: NT$ {pay_amt_3:,.2f}
PAY_AMT4: NT$ {pay_amt_4:,.2f}
PAY_AMT5: NT$ {pay_amt_5:,.2f}
PAY_AMT6: NT$ {pay_amt_6:,.2f}

7. SHAP EXPLANATION

{shap_report_text}

Positive SHAP values push the model output toward default.
Negative SHAP values push it away from default.

SHAP values represent model contributions, not causal effects
or direct percentage-point changes in default probability.

8. IMPORTANT LIMITATIONS

- This is an educational machine learning prototype.
- The model uses historical Taiwan credit card data from 2005.
- The prediction is an estimate, not a confirmed outcome.
- This report must not be used as the sole basis for
  real-world credit approval or rejection.
- Model predictions do not guarantee future outcomes.

==================================================
END OF REPORT
"""

                st.download_button(
                    label="Download Customer Risk Report",
                    data=customer_report,
                    file_name=f"customer_risk_report_{prediction_id}.txt",
                    mime="text/plain",
                    width="stretch"
                )
                # ------------------------------------------
                # DOWNLOAD CUSTOMER PDF REPORT
                # ------------------------------------------

                try:
                    pdf_report = generate_customer_pdf_report(
                        prediction_id=prediction_id,
                        probability=probability,
                        risk_category=risk_category,
                        predicted_class=predicted_class,
                        customer_data=customer_data,
                        shap_contributions=(
                            shap_result["feature_contributions"]
                            if shap_result is not None
                            else None
                        )
                    )

                    st.download_button(
                        label="Download Customer Risk Report (PDF)",
                        data=pdf_report,
                        file_name=f"customer_risk_report_{prediction_id}.pdf",
                        mime="application/pdf",
                        width="stretch"
                    )

                except Exception as pdf_error:

                    st.warning(
                        f"Unable to generate PDF report: {pdf_error}"
                    )

                st.info(
                    "This is an educational machine learning prototype. "
                    "Predictions are estimates and should not be used as "
                    "the sole basis for real credit approval or rejection."
                )

            else:

                st.error(
                    f"API Error ({response.status_code}): {response.text}"
                )

        except requests.exceptions.RequestException as error:

            st.error(f"Could not connect to FastAPI: {error}")


# ==================================================
# 3. PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.header("Prediction History")

    st.write(
        "View previously generated customer risk predictions."
    )

    try:

        response = requests.get(
            f"{API_URL}/history",
            params={"limit": 100},
            timeout=30
        )

        if response.status_code == 200:

            data = response.json()
            predictions = data["predictions"]

            if predictions:

                df = pd.DataFrame(predictions)

                df["default_probability"] = (
                    df["default_probability"].astype(float)
                )

                df["created_at"] = pd.to_datetime(
                    df["created_at"]
                )

                df = df.rename(columns={
                    "prediction_id": "Prediction ID",
                    "default_probability": "Default Probability (%)",
                    "risk_category": "Risk Category",
                    "predicted_class": "Predicted Class",
                    "model_name": "Model",
                    "created_at": "Created At"
                })

                st.subheader("Prediction Overview")

                col1, col2, col3 = st.columns(3)

                total = len(predictions)

                high_risk = sum(
                    p["risk_category"] == "High Risk"
                    for p in predictions
                )

                low_risk = sum(
                    p["risk_category"] == "Low Risk"
                    for p in predictions
                )

                col1.metric("Total Predictions", total)
                col2.metric("High Risk", high_risk)
                col3.metric("Low Risk", low_risk)

                st.divider()

                st.subheader("Risk Distribution")

                risk_counts = (
                    df["Risk Category"]
                    .value_counts()
                    .reindex(
                        ["Low Risk", "Medium Risk", "High Risk"],
                        fill_value=0
                    )
                )

                chart_data = pd.DataFrame({
                    "Risk Category": risk_counts.index,
                    "Number of Predictions": risk_counts.values
                })

                st.bar_chart(
                    chart_data,
                    x="Risk Category",
                    y="Number of Predictions",
                    color="Risk Category",
                    width="stretch"
                )

                st.divider()

                st.subheader("Default Probability Trend")

                trend_data = df.sort_values("Created At")

                st.line_chart(
                    trend_data,
                    x="Created At",
                    y="Default Probability (%)",
                    width="stretch"
                )

                st.divider()

                st.subheader("Recent Predictions")

                st.dataframe(
                    df,
                    width="stretch",
                    hide_index=True
                )

            else:

                st.info("No prediction records found.")

        else:

            st.error(f"API Error: {response.status_code}")

    except requests.exceptions.RequestException as error:

        st.error(f"Could not connect to API: {error}")


# ==================================================
# 4. FAIRNESS ANALYSIS
# ==================================================

elif page == "Fairness Analysis":

    st.header("Model Fairness Analysis")

    st.write(
        "Evaluate how the credit risk prediction model performs "
        "across different sensitive attribute groups."
    )

    if REPORT_PATH.exists():

        fairness_df = pd.read_csv(REPORT_PATH)

        st.subheader("Group-wise Performance Metrics")

        st.dataframe(
            fairness_df,
            width="stretch",
            hide_index=True
        )

        st.divider()

        st.subheader("Fairness Metric Comparisons")

        charts = [
            ("Accuracy", "accuracy_fairness.png"),
            ("Precision", "precision_fairness.png"),
            ("Recall", "recall_fairness.png"),
            ("False Positive Rate", "false_positive_rate_fairness.png"),
            ("False Negative Rate", "false_negative_rate_fairness.png"),
            ("Prediction Rate", "prediction_rate_fairness.png")
        ]

        for metric, filename in charts:

            chart_path = FIGURES_DIR / filename

            if chart_path.exists():

                st.subheader(metric)

                st.image(
                    str(chart_path),
                    width="stretch"
                )

            else:

                st.warning(f"Chart not found: {filename}")

        st.divider()

        st.subheader("Understanding Fairness Metrics")

        st.markdown(
            """
            - **Accuracy:** Proportion of all predictions that are correct.
            - **Precision:** Proportion of predicted defaulters who actually defaulted.
            - **Recall:** Proportion of actual defaulters correctly identified.
            - **False Positive Rate:** Proportion of non-defaulters incorrectly classified as defaulters.
            - **False Negative Rate:** Proportion of actual defaulters incorrectly classified as non-defaulters.
            - **Prediction Rate:** Proportion of customers classified as potential defaulters.
            """
        )

        st.info(
            "SEX was excluded from the model's prediction features "
            "and retained only for this fairness audit. Differences "
            "between groups do not independently establish bias or "
            "discrimination. This is an initial group-level audit, "
            "not a complete fairness certification."
        )

    else:

        st.error(
            "Fairness report not found. "
            "Run python src/fairness_analysis.py first."
        )


# ==================================================
# 5. MODEL MONITORING
# ==================================================

elif page == "Model Monitoring":

    st.header("Model Monitoring & Analytics")

    st.write(
        "Monitor prediction activity, customer risk distribution, "
        "data drift and model performance."
    )

    # ----------------------------------------------
    # 1. PREDICTION MONITORING
    # ----------------------------------------------

    st.subheader("1. Prediction Monitoring")

    try:

        with st.spinner("Loading prediction monitoring data..."):

            monitoring_df = get_monitoring_data(limit=500)

        if monitoring_df is None:

            st.info(
                "No prediction records are currently available. "
                "Generate a customer prediction first."
            )

        else:

            summary = get_monitoring_summary(monitoring_df)

            st.subheader("Prediction Monitoring Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Predictions",
                summary["total_predictions"]
            )

            col2.metric(
                "Average Default Probability",
                f'{summary["average_probability"]:.2f}%'
            )

            col3.metric(
                "High Risk Percentage",
                f'{summary["high_risk_percentage"]:.2f}%'
            )

            st.divider()

            st.subheader("Risk Category Overview")

            col1, col2, col3 = st.columns(3)

            col1.metric("Low Risk", summary["low_risk_count"])
            col2.metric("Medium Risk", summary["medium_risk_count"])
            col3.metric("High Risk", summary["high_risk_count"])

            st.divider()

            st.subheader("Prediction Risk Distribution")

            distribution_df = get_risk_distribution(monitoring_df)

            st.bar_chart(
                distribution_df,
                x="Risk Category",
                y="Number of Predictions",
                color="Risk Category",
                width="stretch"
            )

            st.divider()

            st.subheader("Daily Prediction Activity")

            trend_df = get_prediction_trend(monitoring_df)

            st.line_chart(
                trend_df,
                x="Date",
                y="Total_Predictions",
                width="stretch"
            )

            st.divider()

            st.subheader("Daily Average Default Probability")

            st.line_chart(
                trend_df,
                x="Date",
                y="Average_Default_Probability",
                width="stretch"
            )

            st.divider()

            st.subheader("Daily Monitoring Records")

            st.dataframe(
                trend_df,
                width="stretch",
                hide_index=True
            )

            st.info(
                "These metrics monitor prediction activity and output "
                "patterns. They do not establish actual model accuracy "
                "over time."
            )

    except Exception as error:

        st.error(
            f"Unable to load prediction monitoring data: {error}"
        )

    # ----------------------------------------------
    # 2. DATA DRIFT DETECTION
    # ----------------------------------------------

    st.divider()

    st.subheader("2. Data Drift Detection")

    st.write(
        "Compare incoming customer feature distributions against "
        "the original training dataset using Population Stability "
        "Index (PSI)."
    )

    try:

        with st.spinner("Checking customer data and baseline..."):

            baseline_df = load_baseline_data()
            current_df = load_current_data(limit=500)

        current_sample_size = len(current_df)

        col1, col2, col3 = st.columns(3)

        col1.metric("Baseline Records", f"{len(baseline_df):,}")
        col2.metric("Current Prediction Records", current_sample_size)
        col3.metric("Minimum Required Records", MINIMUM_SAMPLE_SIZE)

        st.divider()

        if current_df.empty:

            st.warning(
                "No customer feature records are available. "
                "Generate predictions first."
            )

        elif current_sample_size < MINIMUM_SAMPLE_SIZE:

            st.warning(
                "Insufficient Data: More prediction records "
                "are needed before preliminary drift analysis."
            )

            st.progress(
                min(
                    current_sample_size / MINIMUM_SAMPLE_SIZE,
                    1.0
                )
            )

            st.write(f"Available: **{current_sample_size}** records")
            st.write(f"Required: **{MINIMUM_SAMPLE_SIZE}** records")

            st.info(
                "PSI calculation skipped to prevent misleading "
                "drift alerts. This does not mean that drift "
                "is present or absent."
            )

        else:

            drift_results = detect_data_drift(
                baseline_df,
                current_df
            )

            drift_summary = get_drift_summary(
                drift_results,
                current_sample_size
            )

            st.success("Preliminary drift analysis completed.")

            st.subheader("Overall Drift Status")

            st.write(f"**{drift_summary['Overall Status']}**")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "No Significant Drift",
                drift_summary["No Significant Drift"]
            )

            col2.metric(
                "Moderate Drift",
                drift_summary["Moderate Drift"]
            )

            col3.metric(
                "Significant Drift",
                drift_summary["Significant Drift"]
            )

            col4.metric(
                "Features Analyzed",
                drift_summary["Features Analyzed"]
            )

            st.caption(
                f"Current prediction records: "
                f"{drift_summary['Current Prediction Records']}"
            )

            st.divider()

            st.subheader("Feature-wise PSI Results")

            display_df = drift_results.sort_values(
                "PSI",
                ascending=False,
                na_position="last"
            )

            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True
            )

            st.divider()

            st.subheader("Feature-wise PSI Visualization")

            chart_df = (
                display_df[["Feature", "PSI"]]
                .dropna()
                .copy()
            )

            if not chart_df.empty:

                st.bar_chart(
                    chart_df,
                    x="Feature",
                    y="PSI",
                    width="stretch"
                )

            else:

                st.warning(
                    "No valid PSI values are available to visualize."
                )

            st.divider()

            st.subheader("Understanding PSI")

            st.markdown(
                """
                | PSI Value | Interpretation |
                |---|---|
                | Below 0.10 | No significant drift |
                | 0.10–0.25 | Moderate drift |
                | Above 0.25 | Significant drift |
                """
            )

            st.caption(
                "These are commonly used heuristic thresholds, "
                "not universal statistical guarantees."
            )

            st.info(
                "PSI measures changes in input feature distributions. "
                "It does not prove reduced model accuracy or detect "
                "concept drift."
            )

    except Exception as drift_error:

        st.error(
            f"Unable to perform drift analysis: {drift_error}"
        )

    # ----------------------------------------------
    # 3. ACTUAL OUTCOME MANAGEMENT
    # ----------------------------------------------

    st.divider()

    st.subheader("3. Actual Outcome Management")

    st.write(
        "Record verified customer outcomes to evaluate "
        "the model's actual prediction performance."
    )

    with st.form("actual_outcome_form"):

        prediction_id = st.number_input(
            "Prediction ID",
            min_value=1,
            step=1,
            value=1
        )

        actual_outcome = st.selectbox(
            "Verified Actual Outcome",
            options=[0, 1],
            format_func=lambda value: (
                "No Default (0)" if value == 0
                else "Default (1)"
            )
        )

        outcome_submitted = st.form_submit_button(
            "Save Actual Outcome",
            width="stretch"
        )

    if outcome_submitted:

        try:

            response = requests.put(
                f"{API_URL}/predictions/{int(prediction_id)}/actual-outcome",
                json={
                    "actual_default": int(actual_outcome)
                },
                timeout=30
            )

            if response.status_code == 200:

                st.success(
                    f"Actual outcome saved successfully "
                    f"for Prediction ID {int(prediction_id)}."
                )

            else:

                try:
                    error_message = response.json().get(
                        "detail",
                        response.text
                    )
                except ValueError:
                    error_message = response.text

                st.error(
                    f"Unable to save outcome: {error_message}"
                )

        except requests.exceptions.RequestException as error:

            st.error(
                f"Could not connect to FastAPI: {error}"
            )

    st.caption(
        "Only record outcomes that have been genuinely verified. "
        "Do not treat model-generated predictions as actual outcomes."
    )

    # ----------------------------------------------
    # 4. HELD-OUT TEST DATASET EVALUATION
    # ----------------------------------------------

    st.divider()

    st.subheader("4. Held-Out Test Dataset Evaluation")

    st.write(
        "Evaluate the tuned Random Forest model using the original "
        "held-out test dataset containing 6,000 records with known "
        "actual outcomes."
    )

    try:

        with st.spinner("Evaluating the held-out test dataset..."):

            holdout_results = evaluate_holdout_model()

        st.success("Held-out evaluation completed successfully.")

        st.caption(
            f"Model: {holdout_results['model_name']} | "
            f"Test records: {holdout_results['total_test_records']:,}"
        )

        st.divider()

        st.subheader("Test Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Test Records",
            f"{holdout_results['total_test_records']:,}"
        )

        col2.metric(
            "Actual Non-Defaults",
            f"{holdout_results['actual_non_default_records']:,}"
        )

        col3.metric(
            "Actual Defaults",
            f"{holdout_results['actual_default_records']:,}"
        )

        st.divider()

        st.subheader("Held-Out Model Performance")

        metrics = holdout_results["metrics"]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Precision",
            f"{metrics['precision'] * 100:.2f}%"
        )

        col3.metric(
            "Recall",
            f"{metrics['recall'] * 100:.2f}%"
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "F1 Score",
            f"{metrics['f1_score'] * 100:.2f}%"
        )

        col5.metric(
            "ROC-AUC",
            f"{metrics['roc_auc'] * 100:.2f}%"
        )

        col6.metric(
            "PR-AUC",
            f"{metrics['pr_auc'] * 100:.2f}%"
        )

        st.divider()

        st.subheader("Held-Out Confusion Matrix")

        confusion_df = pd.DataFrame(
            holdout_results["confusion_matrix"],
            index=[
                "Actual: No Default",
                "Actual: Default"
            ],
            columns=[
                "Predicted: No Default",
                "Predicted: Default"
            ]
        )

        st.table(confusion_df)

        st.caption(
            "Rows represent actual outcomes; columns represent "
            "model predictions."
        )

        st.divider()

        st.subheader("Classification Report")

        st.code(
            holdout_results["classification_report"],
            language="text"
        )
        # ------------------------------------------
        # DOWNLOAD MODEL EVALUATION REPORT
        # ------------------------------------------

        st.divider()

        st.subheader("Download Model Evaluation Report")

        report_metrics = holdout_results["metrics"]

        confusion_report = pd.DataFrame(
            holdout_results["confusion_matrix"],
            index=[
                "Actual: No Default",
                "Actual: Default"
            ],
            columns=[
                "Predicted: No Default",
                "Predicted: Default"
            ]
        )

        report_content = f"""
CREDIT RISK PREDICTION AND ASSESSMENT SYSTEM
MODEL EVALUATION REPORT
==================================================

1. MODEL INFORMATION

Model: {holdout_results['model_name']}
Evaluation Type: Held-Out Test Dataset Evaluation
Total Test Records: {holdout_results['total_test_records']}

2. TEST DATASET OVERVIEW

Actual Non-Default Records:
{holdout_results['actual_non_default_records']}

Actual Default Records:
{holdout_results['actual_default_records']}

3. MODEL PERFORMANCE METRICS

Accuracy:  {report_metrics['accuracy'] * 100:.2f}%
Precision: {report_metrics['precision'] * 100:.2f}%
Recall:    {report_metrics['recall'] * 100:.2f}%
F1 Score:  {report_metrics['f1_score'] * 100:.2f}%
ROC-AUC:   {report_metrics['roc_auc'] * 100:.2f}%
PR-AUC:    {report_metrics['pr_auc'] * 100:.2f}%

4. CONFUSION MATRIX

{confusion_report.to_string()}

5. CLASSIFICATION REPORT

{holdout_results['classification_report']}

6. METRIC INTERPRETATION

Accuracy:
Measures the overall proportion of correct predictions.

Precision:
Measures how many predicted defaulters actually defaulted.

Recall:
Measures how many actual defaulters were identified.

F1 Score:
Balances precision and recall.

ROC-AUC:
Measures the model's ability to distinguish between
default and non-default cases across classification thresholds.

PR-AUC:
Summarizes the precision-recall trade-off and is useful
when working with imbalanced classification datasets.

7. IMPORTANT LIMITATIONS

- This evaluation uses a historical Taiwan credit card
  default dataset from 2005.
- The dataset may not represent current credit behaviour
  or customers from other countries.
- This project is an educational machine learning prototype.
- The results do not establish suitability for real-world
  credit approval or lending decisions.
- The evaluation results are not guarantees of future
  model performance.

==================================================
END OF REPORT
"""

        st.download_button(
            label="Download Model Evaluation Report",
            data=report_content,
            file_name="credit_risk_model_evaluation_report.txt",
            mime="text/plain",
            width="stretch"
        )

        # ------------------------------------------
        # MODEL EVALUATION VISUALIZATIONS
        # ------------------------------------------

        st.divider()

        st.subheader("Model Evaluation Visualizations")

        st.write(
            "Visual representations of classification performance, "
            "including confusion matrix, ROC curve and "
            "precision-recall curve."
        )

        # 1. Confusion Matrix Visualization

        st.markdown("### 1. Confusion Matrix Heatmap")

        confusion_path = FIGURES_DIR / "confusion_matrices.png"

        if confusion_path.exists():

            st.image(
                str(confusion_path),
                caption="Saved Confusion Matrix Visualization",
                width="stretch"
            )

        else:

            st.warning(
                "Confusion matrix visualization not found."
            )

        # 2. ROC Curve

        st.markdown("### 2. ROC Curve")

        roc_path = FIGURES_DIR / "roc_curve.png"

        if roc_path.exists():

            st.image(
                str(roc_path),
                caption="Saved ROC Curve Visualization",
                width="stretch"
            )

        else:

            st.warning(
                "ROC curve visualization not found."
            )

        # 3. Precision-Recall Curve

        st.markdown("### 3. Precision-Recall Curve")

        pr_path = FIGURES_DIR / "precision_recall_curve.png"

        if pr_path.exists():

            st.image(
                str(pr_path),
                caption="Saved Precision-Recall Curve Visualization",
                width="stretch"
            )

        else:

            st.warning(
                "Precision-recall curve visualization not found."
            )

        st.caption(
            "These visualizations were generated using the tuned "
            "Random Forest model and the same held-out test dataset "
            "used for the evaluation above."
        )

        st.divider()

        st.subheader("Understanding the Results")

        st.markdown(
            """
            - **Accuracy:** Overall proportion of correct predictions.
            - **Precision:** How many predicted defaulters actually defaulted.
            - **Recall:** How many actual defaulters were identified.
            - **F1 Score:** Balance between precision and recall.
            - **ROC-AUC:** Ability to distinguish between default and non-default cases.
            - **PR-AUC:** Summarizes precision-recall performance, particularly useful with imbalanced classes.
            """
        )

        st.info(
            "These results represent evaluation on the original held-out "
            "test dataset. They are not live production performance "
            "measurements or guarantees of future results."
        )

    except Exception as evaluation_error:

        st.error(
            f"Unable to evaluate the held-out test dataset: "
            f"{evaluation_error}"
        )

    # ----------------------------------------------
    # 5. LIVE MODEL PERFORMANCE MONITORING
    # ----------------------------------------------

    st.divider()

    st.subheader("5. Live Model Performance Monitoring")

    st.write(
        "Evaluate actual model performance by comparing recorded "
        "predictions against subsequently verified customer outcomes."
    )

    try:

        with st.spinner("Calculating model performance metrics..."):

            performance = calculate_performance_metrics()

        st.metric(
            "Labeled Predictions",
            performance["total_labeled_records"]
        )

        if performance["status"] != "Available":

            st.warning(performance["message"])

        else:

            metrics = performance["metrics"]

            st.divider()

            st.subheader("Actual Model Performance")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Accuracy",
                f"{metrics['accuracy'] * 100:.2f}%"
            )

            col2.metric(
                "Precision",
                f"{metrics['precision'] * 100:.2f}%"
            )

            col3.metric(
                "Recall",
                f"{metrics['recall'] * 100:.2f}%"
            )

            col4.metric(
                "F1 Score",
                f"{metrics['f1_score'] * 100:.2f}%"
            )

            st.divider()

            col1, col2 = st.columns(2)

            with col1:

                if metrics["roc_auc"] is not None:

                    st.metric(
                        "ROC-AUC",
                        f"{metrics['roc_auc'] * 100:.2f}%"
                    )

                else:

                    st.metric("ROC-AUC", "Unavailable")

                    st.caption(performance["roc_auc_note"])

            with col2:

                st.metric(
                    "Evaluated Records",
                    performance["total_labeled_records"]
                )

            st.divider()

            st.subheader("Confusion Matrix")

            confusion_df = pd.DataFrame(
                performance["confusion_matrix"],
                index=[
                    "Actual: No Default",
                    "Actual: Default"
                ],
                columns=[
                    "Predicted: No Default",
                    "Predicted: Default"
                ]
            )

            st.table(confusion_df)

            st.divider()

            st.subheader("Performance Interpretation")

            st.markdown(
                """
                - **Accuracy:** Overall proportion of correct predictions.
                - **Precision:** How many predicted defaulters actually defaulted.
                - **Recall:** How many actual defaulters were identified.
                - **F1 Score:** Balance between precision and recall.
                - **ROC-AUC:** Ability to distinguish between the two actual classes.
                """
            )

            if performance["total_labeled_records"] < 100:

                st.warning(
                    "Insufficient labeled observations for reliable "
                    "performance evaluation. Current metrics are "
                    "descriptive only and should not be treated as "
                    "representative model performance."
                )

            else:

                st.info(
                    "Metrics are calculated from labeled prediction "
                    "records. Their reliability depends on the quality "
                    "and representativeness of the recorded outcomes."
                )

    except Exception as performance_error:

        st.error(
            f"Unable to calculate model performance: {performance_error}"
        )
