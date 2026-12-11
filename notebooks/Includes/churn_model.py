"""BancoBricks churn model: train on bb_ml.churn_features, register in Unity Catalog, batch-score into
bb_gold.customer_churn_scores (PII-free: only customer_ref, slice dimensions, score, tier, main driver).

Used by 00_Setup_Instructor (step B) and explained in 03_Demo_Herramientas.
"""
from __future__ import annotations

NUMERIC = ["tenure_months", "products_count", "avg_balance_mxn", "balance_trend_3m_pct", "logins_30d",
           "complaints_90d", "fee_charged_mxn_last_month", "card_spend_trend_pct", "transfers_to_fintech_30d"]
CATEGORICAL = ["region", "segment", "age_band", "primary_channel"]
LABEL = "churned_90d"
HIGH, MEDIUM = 0.20, 0.08   # risk tiers on the predicted probability (base churn rate ~6.5%)


def main_driver(row) -> str:
    """Business-readable driver: the largest risk contribution among the five playbook drivers."""
    contrib = {
        "fees": 0.018 * row["fee_charged_mxn_last_month"],
        "service_issues": 0.45 * row["complaints_90d"],
        "competitor_rates": 0.55 * row["transfers_to_fintech_30d"] + 0.025 * max(0.0, -row["balance_trend_3m_pct"]),
        "rewards": 0.035 * max(0.0, -row["card_spend_trend_pct"]) * (1.0 if row["segment"] == "premium" else 0.3),
        "low_engagement": 0.03 * (40 - min(row["logins_30d"], 40)) * 0.5,
    }
    return max(contrib, key=contrib.get)


def train_and_score(spark, catalog: str, *, register: bool = True) -> dict:
    import mlflow
    import pandas as pd
    from mlflow.models import infer_signature
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    pdf = spark.table(f"{catalog}.bb_ml.churn_features").toPandas()
    pdf["has_payroll_deposit"] = pdf["has_payroll_deposit"].astype(int)
    for c in NUMERIC:                       # Spark DECIMAL -> Python Decimal: cast for sklearn + the MLflow signature
        pdf[c] = pdf[c].astype(float)
    features = NUMERIC + ["has_payroll_deposit"] + CATEGORICAL
    X, y = pdf[features], pdf[LABEL].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)

    model = Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
                                   remainder="passthrough")),
        ("clf", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=4, random_state=7)),
    ])
    mlflow.set_registry_uri("databricks-uc")
    uc_name = f"{catalog}.bb_ml.churn_model"
    with mlflow.start_run(run_name="bancobricks_churn_model") as run:
        model.fit(X_tr, y_tr)
        auc = float(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]))
        mlflow.log_metric("test_auc", auc)
        mlflow.log_params({"model": "HistGradientBoostingClassifier", "max_iter": 200, "max_depth": 4})
        info = None
        if register:
            info = mlflow.sklearn.log_model(model, name="model", signature=infer_signature(X_te, model.predict_proba(X_te)[:, 1]),
                                            input_example=X_te.head(3), registered_model_name=uc_name)
    version = None
    if register:
        from mlflow import MlflowClient
        client = MlflowClient(registry_uri="databricks-uc")
        version = info.registered_model_version
        client.set_registered_model_alias(uc_name, "champion", version)

    pdf["churn_score"] = model.predict_proba(X)[:, 1]
    pdf["risk_tier"] = pd.cut(pdf["churn_score"], [-1, MEDIUM, HIGH, 2], labels=["low", "medium", "high"]).astype(str)
    pdf["main_driver"] = pdf.apply(main_driver, axis=1)
    out = pdf[["customer_ref", "region", "segment", "age_band", "primary_channel", "tenure_months",
               "churn_score", "risk_tier", "main_driver"]].copy()
    out["scored_at"] = pd.Timestamp("2026-12-08")
    out["model_version"] = str(version or "dev")
    (spark.createDataFrame(out).write.mode("overwrite").option("overwriteSchema", "true")
         .saveAsTable(f"{catalog}.bb_gold.customer_churn_scores"))
    spark.sql(f"""COMMENT ON TABLE {catalog}.bb_gold.customer_churn_scores IS
                  'Daily batch churn scores from the UC model {uc_name}@champion. PII-free: customers are identified only by customer_ref (one-way hash).'""")
    return {"auc": round(auc, 3), "uc_model": uc_name, "version": version, "run_id": run.info.run_id,
            "high_risk": int((pdf["risk_tier"] == "high").sum())}
