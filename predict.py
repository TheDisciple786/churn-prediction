import sys
import json
import pandas as pd
import joblib


def load_artifacts():
    model = joblib.load('model.joblib')
    scaler = joblib.load('scaler.joblib')
    feature_names = joblib.load('feature_names.joblib')
    return model, scaler, feature_names


def parse_input():
    # Accept JSON either via first CLI arg or stdin
    if len(sys.argv) > 1:
        raw = sys.argv[1]
    else:
        raw = sys.stdin.read()
    data = json.loads(raw)
    return data


def main():
    model, scaler, feature_names = load_artifacts()
    data = parse_input()

    # Build DataFrame with single row
    df = pd.DataFrame([data])

    # Apply scaler to known numeric features if present
    cols_to_scale = ['subscription_age', 'bill_avg', 'download_avg', 'upload_avg']
    existing_scale_cols = [c for c in cols_to_scale if c in df.columns]
    if existing_scale_cols:
        # scaler was fit on training columns; handle if some missing by filling 0
        for c in existing_scale_cols:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)
        df[existing_scale_cols] = scaler.transform(df[existing_scale_cols])

    # Ensure all feature columns exist
    for col in feature_names:
        if col not in df.columns:
            df[col] = 0

    df = df[feature_names]

    proba = model.predict_proba(df)[:, 1][0]
    out = {'prediction_proba': float(proba)}
    print(json.dumps(out))


if __name__ == '__main__':
    main()
