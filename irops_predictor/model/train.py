# irops_predictor/model/train.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
import joblib

from .. import dataloader
from ..features import anomaly_detector, risk_scorer


def train_model():
    """
    Main training pipeline:
    1. Load data
    2. Detect anomalies (Phase 1)
    3. Build feature matrix (Phase 2)
    4. Train XGBoost model (Phase 3)
    """
    print("====================================")
    print("=== RUNNING IROPS PREDICTOR TRAINING ===")
    print("====================================")

    # 1) Load all data according to predictor_config.yaml
    data = dataloader.load_all_data()
    flifo_df = data.get("flifo")
    if flifo_df is None or flifo_df.empty:
        print("FLIFO data is missing or empty. Check predictor_config.yaml paths.")
        return

    # 2) Detect anomalies (Phase 1)
    anomalies_df = anomaly_detector.detect_all_anomalies(data)

    # 3) Build feature matrix X and target y (Phase 2)
    # IMPORTANT: use exactly what risk_scorer returns – no hard-coded feature names
    X, y = risk_scorer.build_feature_matrix(flifo_df, anomalies_df)

    print(f"Feature matrix X built with shape: {X.shape}")
    print(f"Target vector y built with shape: {y.shape}")

    # Safety check
    if X.empty or y.empty:
        print("X or y is empty after feature building. Aborting training.")
        return

    # 4) Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 5) Define XGBoost model
    num_classes = len(np.unique(y))
    print(f"Model training with {num_classes} classes.")

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        max_depth=6,
        learning_rate=0.1,
        n_estimators=200,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
    )

    # 6) Fit model
    model.fit(X_train, y_train)

    # 7) Evaluate
    y_pred = model.predict(X_test)

    # Build a dynamic mapping like you had before
    # 0: On-Time, 1: Delay, 2: Cancellation, 3: Diversion
    CLASS_MAP = {0: "On-Time", 1: "Delay", 2: "Cancellation", 3: "Diversion"}

    present_labels = np.unique(np.concatenate((y_test, y_pred)))
    dynamic_labels = sorted(present_labels)
    dynamic_target_names = [
        CLASS_MAP[label] for label in dynamic_labels if label in CLASS_MAP
    ]

    print("\n--- Model Evaluation ---")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=dynamic_labels,
            target_names=dynamic_target_names,
        )
    )

    # 8) Save model & feature list for predict.py
    model_path = "irops_predictor.joblib"
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")

    feature_path = "irops_features.joblib"
    joblib.dump(list(X.columns), feature_path)
    print(f"Feature list saved to {feature_path}")


if __name__ == "__main__":
    train_model()
