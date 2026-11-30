
import argparse
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "churn_xgboost_model.joblib"


def create_features(data):
    data = data.copy()

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    ).fillna(0)

    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    )

    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport",
        "StreamingTV", "StreamingMovies"
    ]

    data["ServicesCount"] = data[service_cols].eq("Yes").sum(axis=1)

    data["AverageMonthlySpend"] = (
        data["TotalCharges"] / data["tenure"].replace(0, 1)
    )

    data["IsLongTermContract"] = data["Contract"].isin(
        ["One year", "Two year"]
    ).astype(int)

    # Remove customerID because it was not used for training
    data = data.drop(columns=["customerID"], errors="ignore")

    return data


def main():
    parser = argparse.ArgumentParser(
        description="Predict customer churn from a CSV file"
    )

    parser.add_argument("input_csv", help="Path to new customer CSV")
    parser.add_argument(
        "--output",
        default="predictions.csv",
        help="Output predictions CSV filename"
    )

    args = parser.parse_args()

    input_path = Path(args.input_csv)
    output_path = Path(args.output)

    if not input_path.is_absolute():
        input_path = Path.cwd() / input_path

    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path

    customers = pd.read_csv(input_path)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    threshold = bundle["threshold"]

    customer_ids = (
        customers["customerID"].copy()
        if "customerID" in customers.columns
        else pd.Series(range(1, len(customers) + 1))
    )

    features = create_features(customers)

    probabilities = model.predict_proba(features)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    results = pd.DataFrame({
        "customerID": customer_ids,
        "churn_probability": probabilities,
        "predicted_churn": ["Yes" if p == 1 else "No" for p in predictions]
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)

    print(f"Predictions saved to: {output_path}")
    print(results.head())


if __name__ == "__main__":
    main()
