# irops_predictor/model/predict.py
import pandas as pd
import joblib
from datetime import timedelta

from ..features import anomaly_detector, risk_scorer
from ..config import load_risk_weights

"""
Phase 4: IROPS Output

This module provides the prediction function that formats
the model's output into the actionable JSON alert.
"""

# Load model and feature list
try:
    MODEL = joblib.load("irops_predictor.joblib")
    MODEL_FEATURES = joblib.load("irops_features.joblib")
    print("Prediction model loaded.")
except FileNotFoundError:
    print("Model file not found. Run run_training.py first.")
    MODEL = None
    MODEL_FEATURES = None

RISK_CONFIG = load_risk_weights()
THRESHOLDS = RISK_CONFIG['thresholds']
CLASS_MAP = {0: 'On-Time', 1: 'Delay', 2: 'Cancellation', 3: 'Diversion'}


def generate_irops_output(flight_id, flifo_df, anomalies_df):
    """
    Generates the final IROPS output for a single flight.
    This is the "API" function.
    """
    if MODEL is None:
        raise ValueError("Model is not loaded. Train the model first.")
        
    # 1. Build the feature vector for just this flight
    # This re-uses the *exact same logic* as training
    X_live, _ = risk_scorer.build_feature_matrix(flifo_df, anomalies_df)
    
    # Ensure columns match the trained model
    X_live = X_live.reindex(columns=MODEL_FEATURES, fill_value=0)
    
    if X_live.empty:
        print(f"No valid data to score for flight {flight_id}")
        return None

    # 2. Make prediction
    prediction_class = MODEL.predict(X_live)[0]
    prediction_proba = MODEL.predict_proba(X_live)[0]
    
    prediction_label = CLASS_MAP[prediction_class]
    prediction_confidence = prediction_proba[prediction_class]

    p_on_time = float(prediction_proba[0])
    p_delay = float(prediction_proba[1])
    p_cancel = float(prediction_proba[2])

    disruption_prob = p_delay + p_cancel
    
    # 3. Get risk score and triggering factors
    total_risk_score = X_live.iloc[0]['total_risk_score']
    
    # Find the anomalies that contributed to this prediction
    flight_data = flifo_df.iloc[0]
    lookback = timedelta(hours=6) # Should get from config
    window_start = flight_data['scheduled_departure_time'] - lookback
    window_end = flight_data['scheduled_departure_time']
    
    window_anomalies = anomalies_df[
        (anomalies_df['timestamp'] >= window_start) &
        (anomalies_df['timestamp'] < window_end)
    ]
    triggering_factors = window_anomalies[
        (window_anomalies['entity_id'] == flight_data['tail_number']) |
        (window_anomalies['entity_id'] == flight_data['origin_airport'])
        # TODO: Add crew/flight_id
    ].to_dict('records')
    
    # 4. Determine recommended action based on risk score 
    if total_risk_score > THRESHOLDS['automatic_mitigation_trigger']:
        action = "AUTOMATIC: Trigger mitigation workflow (e.g., crew re-assignment, re-accommodation)"
    elif total_risk_score > THRESHOLDS['human_review_required']:
        action = "MANUAL: Escalate to NOC/SOCC controller for review"
    else:
        action = "MONITOR: Continue monitoring"

    # 5. Format the final JSON output
    output = {
        'flight_id': flight_id,
        'prediction': prediction_label,
        'probability': round(prediction_confidence, 4),  # probability of *that* class
        'risk_score': round(total_risk_score, 2),
        'timestamp': pd.Timestamp.now().isoformat(),
        'recommended_action': action,
        'triggering_factors': triggering_factors,

        # NEW: explicit probation view
        'disruption_probability': round(disruption_prob, 4),
        'class_probabilities': {
            'On-Time': p_on_time,
            'Delay': p_delay,
            'Cancellation': p_cancel
        }
    }

    
    return output