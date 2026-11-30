# Credit Risk Prediction & Assessment System

An end-to-end Machine Learning application that predicts the probability of credit card default, categorizes customers into risk levels, and provides explainable predictions using SHAP.

The system also includes model evaluation, fairness analysis, data drift detection, prediction history, and performance monitoring.

## Project Overview

This project uses historical credit card customer data to predict whether a customer is likely to default on their payment next month.

It combines machine learning, explainable AI, model monitoring, and an interactive dashboard to demonstrate a complete credit-risk assessment workflow.

**Project Type:** End-to-End Machine Learning Project
**Domain:** Finance / Credit Risk Analytics
**Primary Model:** Tuned Random Forest Classifier

## Dataset

This project uses the **Default of Credit Card Clients Dataset** from the UCI Machine Learning Repository.

- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
- **Total Records:** 30,000
- **Input Features:** 23 original features, with additional engineered features
- **Target Variable:** Default payment next month
- **Data Period:** April–September 2005
- **License:** CC BY 4.0

### Dataset Description

The dataset contains customer financial and repayment information, including:

- Credit limit and age
- Education and marital status
- Historical repayment status
- Monthly bill amounts
- Previous payment amounts

The target variable indicates whether a customer defaulted on their payment in the following month.

**Preprocessing:** The project includes data cleaning, categorical encoding, feature scaling, feature engineering, and stratified train-test splitting.

The sensitive `SEX` feature is excluded from the primary prediction model and retained separately for fairness analysis.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Data Visualization | Matplotlib, Seaborn |
| Database | PostgreSQL |
| Database Integration | SQLAlchemy, Psycopg2 |
| Backend API | FastAPI |
| Frontend Dashboard | Streamlit |
| Model Persistence | Joblib / Pickle |
| Environment Management | Python Virtual Environment |
| Version Control | Git, GitHub |

### Key Machine Learning Techniques

- Logistic Regression
- Random Forest Classification
- XGBoost Classification
- RandomizedSearchCV for hyperparameter tuning
- Stratified train-test splitting
- Cross-validation
- Classification threshold analysis
- SHAP-based explainability

## Key Features

### 1. Credit Risk Prediction
- Predicts the probability of customer default.
- Categorizes customers into Low, Medium, and High Risk.
- Uses a tuned Random Forest classification model.

### 2. Explainable AI
- Uses SHAP to explain individual customer predictions.
- Identifies features contributing toward or away from predicted default risk.
- Provides customer-level explanations.

### 3. Model Evaluation
- Compares Logistic Regression, Random Forest, and XGBoost.
- Uses accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.
- Includes confusion matrices, ROC curves, and Precision-Recall curves.

### 4. Fairness Analysis
- Evaluates model performance across demographic groups.
- Examines differences in precision, recall, false-positive rates, and false-negative rates.
- Keeps the sensitive `SEX` feature out of the primary prediction model.

### 5. Prediction History
- Stores customer predictions in PostgreSQL.
- Tracks default probabilities and risk categories.
- Displays prediction history and risk distributions.

### 6. Model Monitoring
- Monitors prediction activity and risk distribution.
- Detects feature drift using Population Stability Index (PSI).
- Supports recording verified customer outcomes.
- Evaluates live performance when labeled outcomes become available.

### 7. Interactive Dashboard and API
- Streamlit dashboard for customer risk assessment and monitoring.
- FastAPI backend for prediction and database operations.
- Downloadable model evaluation and individual customer reports in TXT/PDF formats.

## Model Performance

The final model selected for the application is a **Tuned Random Forest Classifier**.

Evaluation was performed on a separate held-out test dataset containing 6,000 records.

### Test Results

| Metric | Score |
|---|---:|
| Accuracy | 77.75% |
| Precision | 49.75% |
| Recall | 58.85% |
| F1 Score | 53.92% |
| ROC-AUC | 77.23% |
| PR-AUC | 55.33% |

### Confusion Matrix

| Actual / Predicted | No Default | Default |
|---|---:|---:|
| No Default | 3,884 | 789 |
| Default | 546 | 781 |

### Model Selection

Three machine learning models were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

Random Forest was selected based on its overall performance, including the best F1-score among the evaluated baseline and tuned models.

**Note:** These results are based on a historical Taiwan credit card dataset from 2005. They do not establish suitability for real-world lending decisions.

## Project Structure

```text
credit-risk-prediction/
│
├── data/
│   ├── raw/                  # Original dataset (not tracked by Git)
│   └── processed/            # Cleaned and processed data
│
├── models/
│   ├── best_random_forest.pkl
│   └── best_xgboost.pkl
│
├── reports/
│   ├── figures/              # Model and fairness visualizations
│   ├── fairness_metrics.csv
│   ├── model_comparison.csv
│   ├── threshold_analysis.csv
│   └── tuned_model_comparison.csv
│
├── src/
│   ├── api.py
│   ├── preprocess_data.py
│   ├── feature_engineering.py
│   ├── split_data.py
│   ├── build_preprocessor.py
│   ├── train_random_forest.py
│   ├── train_xgboost.py
│   ├── compare_models.py
│   ├── tune_random_forest.py
│   ├── tune_xgboost.py
│   ├── optimize_threshold.py
│   ├── predict.py
│   ├── risk_categorization.py
│   ├── explain_customer.py
│   ├── shap_analysis.py
│   ├── fairness_analysis.py
│   ├── drift_detection.py
│   ├── model_monitoring.py
│   ├── performance_monitoring.py
│   ├── holdout_evaluation.py
│   ├── customer_report.py
│   └── database.py
│
├── app.py                    # Streamlit dashboard
├── requirements.txt
├── .gitignore
└── README.md
```
## Installation & Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Prithvi-Raj-1607/credit-risk-prediction.git
cd credit-risk-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root and configure your PostgreSQL database connection:

```env
DATABASE_URL=postgresql://username:password@localhost:5432/credit_risk_db
```

Replace the credentials with your local PostgreSQL configuration.

### 5. Prepare the Dataset

Download the Default of Credit Card Clients dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).

Place the downloaded dataset inside:

```text
data/raw/
```

### 6. Run the Application

Start the FastAPI backend:

```bash
python -m uvicorn api:app --app-dir src --reload
```

Start the Streamlit dashboard in a separate terminal:

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Usage

Once the FastAPI backend and Streamlit dashboard are running, you can explore the following modules:

### Dashboard
View overall model performance, prediction statistics, and credit-risk distribution.

### Customer Risk Prediction
- Enter customer financial and repayment details.
- Generate a default probability.
- View the predicted risk category.
- Explore individual prediction explanations using SHAP.
- Download customer risk reports in TXT and PDF formats.

### Prediction History
Review previously generated predictions, risk categories, and prediction trends.

### Fairness Analysis
Explore model performance across demographic groups and examine potential differences in prediction outcomes.

### Model Monitoring
- Monitor prediction activity.
- Detect changes in input data using PSI.
- Record verified customer outcomes.
- Evaluate model performance using available labeled predictions.
- Review held-out test dataset evaluation results.

## Limitations & Responsible Use

- The dataset represents Taiwanese credit card customers from 2005 and may not reflect current financial behaviour or other geographic markets.
- Model predictions are based on historical patterns and do not establish causation.
- The risk categories use demonstration thresholds and are not validated lending standards.
- Fairness metrics are intended for analysis and do not guarantee the absence of bias.
- Data drift and live performance monitoring depend on sufficient prediction records and verified outcomes.
- The system is an educational and portfolio project, not a production-ready credit scoring solution.

**Responsible Use:** This application should not be used to make actual credit approval, rejection, or lending decisions. Any real-world deployment would require extensive validation, regulatory review, privacy safeguards, and fairness assessments.

## Acknowledgements

- [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) for providing the dataset.
- The open-source Python and machine learning communities for the tools and libraries used in this project.

## Author

**Prithviraj Kapse**

- GitHub: [Prithvi-Raj-1607](https://github.com/Prithvi-Raj-1607)
