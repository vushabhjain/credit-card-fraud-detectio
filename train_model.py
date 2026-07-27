import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import xgboost as xgb

def main():
    print("⏳ 1. Loading Dataset...")
    # Dataset path
    data_path = "data/card_transdata.csv"
    
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print("❌ Error: Could not find 'card_transdata.csv' in the 'data/' folder!")
        print("Please place the downloaded dataset in the 'data' directory.")
        return

    print(f"✅ Loaded dataset with {df.shape[0]:,} rows and {df.shape[1]} columns.\n")

    # Features and Target
    X = df.drop(columns=['fraud'])
    y = df['fraud']

    # 2. Train-Test Split (80% Train, 20% Test)
    print("⏳ 2. Splitting Train & Test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 3. Scaling Numerical Features
    print("⏳ 3. Scaling Features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Handle Class Imbalance using SMOTE
    print("⏳ 4. Applying SMOTE (Synthetic Oversampling for Fraud class)...")
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    
    print(f"   - Original Train Fraud ratio: {y_train.mean():.4f}")
    print(f"   - Resampled Train Fraud ratio: {y_train_resampled.mean():.4f}\n")

    # 5. Train XGBoost Model
    print("⏳ 5. Training XGBoost Classifier...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss'
    )
    model.fit(X_train_resampled, y_train_resampled)

    # 6. Evaluate Model
    print("\n📊 --- MODEL EVALUATION METRICS ---")
    y_pred = model.predict(X_test_scaled)
    y_probs = model.predict_proba(X_test_scaled)[:, 1]

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    auc = roc_auc_score(y_test, y_probs)
    print(f"ROC-AUC Score: {auc:.4f}\n")

    # 7. Save Model & Scaler Artifacts
    print("⏳ 6. Saving Model and Scaler artifacts...")
    joblib.dump(model, "fraud_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(list(X.columns), "feature_names.pkl")
    
    print("🎉 SUCCESS! Saved 'fraud_model.pkl', 'scaler.pkl', and 'feature_names.pkl'.")

if __name__ == "__main__":
    main()