import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import joblib


def main():
    df = pd.read_csv("internet_service_churn.csv")
    if 'id' in df.columns:
        df.drop('id', axis='columns', inplace=True)
    df = df[df.remaining_contract != ' ']

    cols_to_scale = ['subscription_age', 'bill_avg', 'download_avg', 'upload_avg']
    scaler = MinMaxScaler()
    # Fit scaler only on numeric columns that exist
    existing_scale_cols = [c for c in cols_to_scale if c in df.columns]
    if existing_scale_cols:
        df[existing_scale_cols] = scaler.fit_transform(df[existing_scale_cols])

    X = df.drop('churn', axis='columns')
    y = df['churn']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=5)

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42
    )
    xgb.fit(X_train, y_train)

    preds = xgb.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)
    print(f"Trained XGBoost AUC: {auc:.4f}")

    # Save artifacts
    joblib.dump(xgb, 'model.joblib')
    joblib.dump(scaler, 'scaler.joblib')
    joblib.dump(X.columns.tolist(), 'feature_names.joblib')
    print('Saved model.joblib, scaler.joblib, feature_names.joblib')


if __name__ == '__main__':
    main()
