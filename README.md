# Bank Campaign Analytics — End-to-End Data Analysis & Predictive Modeling

A portfolio-grade analytics project using the **UCI Bank Marketing** dataset. It demonstrates a complete workflow: data acquisition, data quality checks, exploratory analysis, statistical testing, customer-response modeling, model evaluation, explainability, and business recommendations.

## Business problem
A bank runs outbound marketing campaigns to promote term deposits. Calling every customer is costly. The objective is to understand response patterns and estimate which customers are more likely to subscribe, so a marketing team can prioritize follow-up more intelligently.

## What this project delivers
- Reproducible download of the public dataset from UCI.
- Data audit: dimensions, data types, duplicates, missing values, and target balance.
- Exploratory analysis with saved charts and summary tables.
- Statistical tests:
  - Chi-square tests for association between categorical variables and subscription.
  - Mann–Whitney U tests for numeric variables.
- Predictive modeling with Logistic Regression and Random Forest.
- Correct preprocessing inside scikit-learn pipelines to avoid train/test leakage.
- Class-imbalance-aware evaluation: precision, recall, F1, ROC-AUC, and average precision (PR-AUC).
- Feature-importance output and a ranked customer-priority file.
- Streamlit dashboard for exploring results and trying a sample prediction.

## Important modeling decision: leakage prevention
The UCI documentation warns that `duration` (call duration) is not known before a call takes place and strongly influences the target. Therefore, **duration is excluded from the primary model** so the model better reflects a pre-call prioritization use case. The project is a decision-support demonstration, not a production banking system.

## Dataset
- Source: UCI Machine Learning Repository, Bank Marketing (dataset ID 222).
- Official page: https://uci-ics-mlr-prod.aws.uci.edu/dataset/222/bank%2Bmarketing
- Download used by the script: https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
- Data: `bank-additional-full.csv` (41,188 records; 20 input variables; target `y`).
- License: CC BY 4.0. Please retain attribution to the dataset creators.
- Citation: Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306.

## Repository structure
```text
bank-campaign-analytics/
├── app.py
├── README.md
├── requirements.txt
├── CITATION.cff
├── LICENSE
├── .gitignore
├── linkedin_post.md
├── src/
│   └── pipeline.py
├── data/
│   └── raw/                 # downloaded automatically; not committed
└── outputs/
    ├── figures/             # generated charts
    └── tables/              # generated CSV reports
```

## Run locally
Python 3.10+ recommended.

```bash
# 1) Download / clone this repository, then enter its folder
python -m venv .venv

# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Run the complete analysis
python src/pipeline.py

# 4) Launch the dashboard
streamlit run app.py
```

The first pipeline run downloads the dataset from UCI. Internet access is required for this first run. Generated results are saved under `outputs/`.

## Main outputs
- `outputs/tables/data_quality_report.csv`
- `outputs/tables/descriptive_statistics.csv`
- `outputs/tables/categorical_association_tests.csv`
- `outputs/tables/numeric_group_tests.csv`
- `outputs/tables/model_comparison.csv`
- `outputs/tables/feature_importance.csv`
- `outputs/tables/top_scored_customers.csv`
- `outputs/figures/target_balance.png`
- `outputs/figures/subscription_by_month.png`
- `outputs/figures/subscription_by_job.png`
- `outputs/figures/roc_curve.png`
- `outputs/figures/precision_recall_curve.png`
- `outputs/figures/confusion_matrix.png`

## Dashboard
The Streamlit dashboard reads the generated output files. Run the pipeline once before launching it. It provides an overview of the campaign, model metrics, charts, and an interactive prediction form.

## Interpretation and limitations
- This dataset represents a Portuguese bank's historical telemarketing campaign; findings may not generalize to other banks, countries, or time periods.
- Statistical association does not establish causation.
- A high model score does not guarantee business value. A real campaign should test the model prospectively and measure incremental lift, cost per acquisition, calibration, and fairness.
- The ranked customer file contains anonymized row identifiers only; it is not a list of real identifiable people.
- The model is intended for learning and portfolio demonstration, not automated credit or eligibility decisions.

## Skills demonstrated
Python · pandas · NumPy · data cleaning · EDA · hypothesis testing · scikit-learn · classification · imbalanced data evaluation · model interpretation · Matplotlib · Streamlit · business storytelling
## Key results & business takeaways
- **Class imbalance:** Subscription rate (`y = yes`) is relatively low compared to `no`, making PR-AUC, recall, and precision essential alongside ROC-AUC.
- **Model comparison:** Compare Logistic Regression vs. Random Forest using PR-AUC, ROC-AUC, and F1-score (replace placeholders below after running `src/pipeline.py`):
  - Best model on PR-AUC: `<Model Name>` (`<PR-AUC score>`, ROC-AUC `<ROC-AUC score>`)
- **Actionable targeting:** Ranking customers by predicted probability allows outbound teams to focus calling capacity on higher-likelihood segments first rather than calling all records uniformly.

