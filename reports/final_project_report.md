# Customer Churn Prediction – Final Project Report

## 1. Problem Statement
Customer churn is a major challenge for telecommunications businesses. This project develops a machine learning model to identify customers likely to discontinue their service and help the business take proactive retention measures.

## 2. Dataset
The Telco Customer Churn dataset contains 7,043 customer records and 21 columns, including demographics, subscribed services, contract details, charges, and churn status. Eight blank TotalCharges values were identified and handled during preprocessing.

## 3. Methodology
- Performed exploratory data analysis and visualized churn patterns.
- Engineered TenureGroup, ServicesCount, AverageMonthlySpend, and IsLongTermContract.
- Built Logistic Regression, Random Forest, and XGBoost classification pipelines.
- Handled class imbalance and tuned Logistic Regression and XGBoost using RandomizedSearchCV with ROC-AUC scoring.
- Selected XGBoost with a probability threshold of approximately 0.555 to target 75% churner recall.

## 4. Results
The selected XGBoost model achieved these results on the held-out test split:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8439 |
| F1-score | 0.6371 |
| Churn recall | 0.75 |

Confusion matrix:

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 810 | 225 |
| Actual Yes | 94 | 280 |

Important predictive features included month-to-month contracts, long-term contract status, fiber optic internet, and the absence of technical support or online security.

## 5. Limitations
- The dataset represents a particular telecom customer population and may not generalize to other businesses.
- Feature importance indicates predictive associations, not causation.
- The threshold prioritizes churner recall; actual campaign costs and capacity should be considered before deployment.
- An earlier project phase evaluated a different split of this same dataset, so the final holdout is not completely untouched by the overall project process.

## 6. Business Recommendations
- Prioritize at-risk month-to-month customers for retention outreach.
- Consider incentives for longer-term contracts.
- Investigate whether technical support and online security offerings can improve retention.
- Monitor model performance and retrain with newer customer data.

## 7. Deliverables
The project includes the exploratory analysis and model comparison notebook, saved tuned XGBoost model, prediction script (src/predict_new.py), and a sample predictions CSV.
