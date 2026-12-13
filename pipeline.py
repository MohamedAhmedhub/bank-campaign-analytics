from pathlib import Path
import zipfile
import io
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay
)
import joblib

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
CSV_NAME = "bank-additional-full.csv"
RANDOM_STATE = 42

for folder in (RAW_DIR, FIG, TAB):
    folder.mkdir(parents=True, exist_ok=True)


def load_data():
    csv_path = RAW_DIR / CSV_NAME
    if not csv_path.exists():
        print("Downloading UCI Bank Marketing dataset...")
        response = requests.get(DATA_URL, timeout=60)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            member = next((n for n in archive.namelist() if n.endswith(CSV_NAME)), None)
            if member is None:
                raise FileNotFoundError(f"{CSV_NAME} not found in UCI archive.")
            csv_path.write_bytes(archive.read(member))
    return pd.read_csv(csv_path, sep=";")


def save_quality_report(df):
    report = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(x) for x in df.dtypes],
        "missing_count": df.isna().sum().values,
        "missing_percent": (df.isna().mean().values * 100).round(2),
        "unique_values": df.nunique().values
    })
    report.to_csv(TAB / "data_quality_report.csv", index=False)
    summary = pd.DataFrame([{
        "rows": len(df),
        "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "target_positive_rate_percent": round((df["y"] == "yes").mean() * 100, 2)
    }])
    summary.to_csv(TAB / "dataset_summary.csv", index=False)


def exploratory_analysis(df):
    df.describe(include="all").transpose().to_csv(TAB / "descriptive_statistics.csv")
    target = df["y"].value_counts().reindex(["no", "yes"])
    plt.figure(figsize=(6, 4))
    target.plot(kind="bar")
    plt.title("Subscription target balance")
    plt.xlabel("Subscribed to term deposit")
    plt.ylabel("Number of customers")
    plt.tight_layout()
    plt.savefig(FIG / "target_balance.png", dpi=160)
    plt.close()

    month_rate = df.groupby("month", observed=False)["y"].apply(lambda s: (s == "yes").mean())
    month_order = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    month_rate = month_rate.reindex([m for m in month_order if m in month_rate.index])
    plt.figure(figsize=(9, 4))
    month_rate.plot(kind="bar")
    plt.title("Subscription rate by contact month")
    plt.xlabel("Month")
    plt.ylabel("Subscription rate")
    plt.tight_layout()
    plt.savefig(FIG / "subscription_by_month.png", dpi=160)
    plt.close()

    job_rate = df.groupby("job", observed=False)["y"].apply(lambda s: (s == "yes").mean()).sort_values()
    plt.figure(figsize=(9, 5))
    job_rate.plot(kind="barh")
    plt.title("Subscription rate by job category")
    plt.xlabel("Subscription rate")
    plt.ylabel("Job")
    plt.tight_layout()
    plt.savefig(FIG / "subscription_by_job.png", dpi=160)
    plt.close()


def statistical_tests(df):
    categorical = ["job", "marital", "education", "housing", "loan", "contact", "month", "poutcome"]
    cat_rows = []
    for col in categorical:
        table = pd.crosstab(df[col], df["y"])
        chi2, p_value, dof, _ = chi2_contingency(table)
        cat_rows.append({"variable": col, "chi2": chi2, "degrees_of_freedom": dof, "p_value": p_value})
    pd.DataFrame(cat_rows).sort_values("p_value").to_csv(TAB / "categorical_association_tests.csv", index=False)

    numeric = ["age", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx",
               "cons.conf.idx", "euribor3m", "nr.employed"]
    num_rows = []
    for col in numeric:
        yes = df.loc[df["y"] == "yes", col].dropna()
        no = df.loc[df["y"] == "no", col].dropna()
        if len(yes) and len(no):
            stat, p_value = mannwhitneyu(yes, no, alternative="two-sided")
            num_rows.append({
                "variable": col, "median_yes": yes.median(), "median_no": no.median(),
                "mann_whitney_u": stat, "p_value": p_value
            })
    pd.DataFrame(num_rows).sort_values("p_value").to_csv(TAB / "numeric_group_tests.csv", index=False)


def build_model(df):
    # duration is deliberately excluded: it is only known after the call.
    drop_cols = ["y", "duration"]
    X = df.drop(columns=drop_cols).copy()
    y = (df["y"] == "yes").astype(int)

    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=350, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1
        )
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    results = []
    fitted = {}
    for name, estimator in models.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", estimator)])
        pipe.fit(X_train, y_train)
        probabilities = pipe.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)
        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities),
            "pr_auc_average_precision": average_precision_score(y_test, probabilities)
        })
        fitted[name] = (pipe, probabilities, predictions)

    metrics = pd.DataFrame(results).sort_values("pr_auc_average_precision", ascending=False)
    metrics.to_csv(TAB / "model_comparison.csv", index=False)

    best_name = metrics.iloc[0]["model"]
    best_pipe, best_prob, best_pred = fitted[best_name]
    joblib.dump(best_pipe, OUT / "best_model.joblib")

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, best_prob, ax=ax)
    ax.set_title(f"ROC curve — {best_name}")
    fig.tight_layout()
    fig.savefig(FIG / "roc_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, best_prob, ax=ax)
    ax.set_title(f"Precision–Recall curve — {best_name}")
    fig.tight_layout()
    fig.savefig(FIG / "precision_recall_curve.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, best_pred, ax=ax)
    ax.set_title(f"Confusion matrix — {best_name}")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Permutation-free native feature importance for the Random Forest model.
    rf_pipe = fitted["Random Forest"][0]
    feature_names = rf_pipe.named_steps["preprocess"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    fi = pd.DataFrame({"feature": feature_names, "importance": importances})
    fi = fi.sort_values("importance", ascending=False).head(20)
    fi.to_csv(TAB / "feature_importance.csv", index=False)

    # An anonymized ranked holdout sample for demonstration, not real identities.
    scored = X_test.copy()
    scored.insert(0, "anonymous_row_id", np.arange(1, len(scored) + 1))
    scored["actual_subscription"] = y_test.values
    scored["predicted_subscription_probability"] = best_prob
    scored.sort_values("predicted_subscription_probability", ascending=False).head(100).to_csv(
        TAB / "top_scored_customers.csv", index=False
    )

    return metrics, best_name


def main():
    df = load_data()
    # Normalize string values and preserve the source's "unknown" category as information.
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    save_quality_report(df)
    exploratory_analysis(df)
    statistical_tests(df)
    metrics, best_name = build_model(df)

    summary = [
        f"Rows analyzed: {len(df):,}",
        f"Columns: {df.shape[1]}",
        f"Subscription rate: {(df['y'] == 'yes').mean():.2%}",
        f"Best model by PR-AUC: {best_name}",
        "",
        "Model comparison:",
        metrics.to_string(index=False),
        "",
        "Note: duration was excluded from the primary model to avoid post-call information leakage."
    ]
    (OUT / "analysis_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"\nAnalysis complete. Results saved to: {OUT}")


if __name__ == "__main__":
    main()
