# Churn Prediction Web App

This project provides a simple React frontend and Node (Express) backend that use a saved XGBoost model to predict churn probability.

Setup

1. Create a Python environment and install requirements:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Train and save model artifacts (runs training and writes `model.joblib`, `scaler.joblib`, `feature_names.joblib`):

```bash
python train_and_save_model.py
```

3. Install backend dependencies and start server:

```bash
cd backend
npm install
npm start
```

4. Install frontend dependencies and start React app:

```bash
cd frontend
npm install
npm start
```

Usage

- Open the React app at `http://localhost:3000`.
- Fill in numeric fields and include any additional categorical fields as JSON in the "Other fields" box (the JSON keys must match the training dataset column names).
- Click Predict — the frontend will call the backend which runs `predict.py` and returns a probability.

Notes

- This implementation calls a Python script from Node to perform predictions. It requires Python and the saved artifacts from the training step.
- Ensure the keys you send match columns used during training; otherwise defaults of 0 will be used for missing features.
