import pandas as pd
df=pd.read_csv("internet_service_churn.csv")
df.drop('id',axis='columns',inplace=True)
df=df[df.remaining_contract!=' ']
cols_to_scale=['subscription_age','bill_avg','download_avg','upload_avg']
from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler()
df[cols_to_scale]=scaler.fit_transform(df[cols_to_scale])
X=df.drop('churn',axis='columns')
y=df['churn']
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=5)
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

xgb = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42
)
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict_proba(X_test)[:, 1]
xgb_auc = roc_auc_score(y_test, xgb_preds)
print("XGBoost AUC:", xgb_auc)