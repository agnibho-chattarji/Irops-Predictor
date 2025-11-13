# irops_predictor/features/risk_scorer.py
import pandas as pd
from datetime import timedelta
from ..config import load_config, load_risk_weights

def build_feature_matrix(flifo_df, anomalies_df):
    """
    Builds the feature matrix (X) and target vector (y) for training.
    """
    config = load_config()['risk_scoring']
    weights = load_risk_weights()['weights']
    lookback_window = timedelta(hours=config.get('lookback_window_hours', 6))
    
    flights_to_score = flifo_df[['flight_id', 'scheduled_departure_time', 
                                 'tail_number', 'origin_airport', 'crew_id']].dropna()
    
    features = []
    
    if anomalies_df.empty:
        print("Warning: No anomalies provided to risk scorer. Feature matrix will be empty.")
        X = pd.DataFrame(columns=['risk_maintenance', 'risk_crew', 'risk_weather', 
                                  'risk_flifo', 'risk_aodb', 'risk_acars', 'total_risk_score'])
        y = pd.Series(name='event_type')
        return X, y

    anomalies_df['timestamp'] = pd.to_datetime(anomalies_df['timestamp']).dt.tz_localize(None)
    flights_to_score['scheduled_departure_time'] = pd.to_datetime(
        flights_to_score['scheduled_departure_time']
    ).dt.tz_localize(None)

    for _, flight in flights_to_score.iterrows():
        window_start = flight['scheduled_departure_time'] - lookback_window
        window_end = flight['scheduled_departure_time']
        
        window_anomalies = anomalies_df[
            (anomalies_df['timestamp'] >= window_start) &
            (anomalies_df['timestamp'] < window_end)
        ]
        
        relevant_anomalies = window_anomalies[
            (window_anomalies['entity_id'] == flight['tail_number']) |
            (window_anomalies['entity_id'] == flight['origin_airport']) |
            (window_anomalies['entity_id'] == flight['flight_id']) |
            (window_anomalies['entity_id'] == flight['crew_id']) |
            (window_anomalies['entity_type'] == 'gate') 
        ]
        
        risk_scores = {}
        for source, weight in weights.items():
            source_anomalies = relevant_anomalies[relevant_anomalies['source'] == source]
            risk_scores[f'risk_{source.lower()}'] = source_anomalies['severity_score'].sum() * weight
            
        total_risk = sum(risk_scores.values())
        
        feature_row = {
            'flight_id': flight['flight_id'],
            **risk_scores,
            'total_risk_score': total_risk
        }
        features.append(feature_row)
        
    if not features:
        print("No features were generated. Check anomaly detection.")
        X = pd.DataFrame(columns=['risk_maintenance', 'risk_crew', 'risk_weather', 
                                  'risk_flifo', 'risk_aodb', 'risk_acars', 'total_risk_score'])
        y = pd.Series(name='event_type')
        return X, y
        
    X = pd.DataFrame(features).set_index('flight_id')
    
    # --- NORMALIZE LABEL STRINGS BEFORE MAPPING ---
    def normalize_event_type(x):
        if not isinstance(x, str):
            return x
        x = x.strip()
        if x in ("Cancelled", "Canceled"):
            return "Cancellation"
        if x in ("Delayed", "Delay"):
            return "Delay"
        if x in ("On Time", "ON-TIME", "ON_TIME"):
            return "On-Time"
        if x in ("Diverted", "DIVERSION"):
            return "Diversion"
        return x
    
    y_df = flifo_df[['flight_id', 'event_type']].drop_duplicates().set_index('flight_id').copy()
    y_df['event_type'] = y_df['event_type'].astype(str).map(normalize_event_type)
    
    Xy = X.join(y_df, how='inner')
    
    if 'event_type' not in Xy.columns:
        print("Error: 'event_type' column missing after join. Check flifo.csv and irops.csv.")
        return X, pd.Series(name='event_type')

    # numeric mapping stays the same
    y_map = {'On-Time': 0, 'Delay': 1, 'Cancellation': 2, 'Diversion': 3}
    y = Xy.pop('event_type').map(y_map)
    
    # If anything still unmapped, you may want to inspect rather than silently set to 0:
    # print("Unmapped labels:", Xy[ y.isna() ]['event_type'].value_counts())
    y = y.fillna(0).astype(int)
    X = Xy
    
    return X, y
