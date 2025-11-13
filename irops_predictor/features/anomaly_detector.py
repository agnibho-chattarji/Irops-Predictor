# irops_predictor/features/anomaly_detector.py
import pandas as pd

"""
Phase 1: Anomaly Detection Engine
This module implements the specific threshold-based rules
defined in 'Solution A: IROPS Predictor' of the features document.

--- UPDATED FOR NEW DATA SCHEMA ---
"""

def detect_flifo_anomalies(flifo_df):
    if flifo_df.empty:
        return pd.DataFrame()
    anomalies = []
    
    # Rule: Delay > 30 minutes from scheduled
    delayed = flifo_df[flifo_df['delay_minutes'] > 30].copy()
    for _, row in delayed.iterrows():
        anomalies.append({
            'entity_id': row['flight_id'],
            'entity_type': 'flight',
            'timestamp': row['scheduled_departure_time'],
            'anomaly_type': 'Flight Time Deviation',
            'details': f"Flight delayed {row['delay_minutes']} min",
            'severity_score': row['delay_minutes'] - 30, 
            'source': 'FLIFO'
        })
    return pd.DataFrame(anomalies)


def detect_crew_anomalies(crew_duty_logs_df):
    if crew_duty_logs_df.empty:
        return pd.DataFrame()
    anomalies = []
    
    # Rule: Crew Rest Period Violations < 8 hours
    # FIX: Column is now 'rest_violation_flag'
    rest_violation = crew_duty_logs_df[crew_duty_logs_df['rest_violation_flag'] == True].copy()
    for _, row in rest_violation.iterrows():
        severity = (8 - row['rest_hours_before']) * 10 
        anomalies.append({
            'entity_id': row['crew_id'],
            'entity_type': 'crew',
            'timestamp': row['duty_start_time'],
            'anomaly_type': 'Crew Rest Period Violation',
            'details': f"Crew rest {row['rest_hours_before']}h (< 8h threshold)",
            'severity_score': severity,
            'source': 'CREW'
        })
        
    # Rule: Crew Duty Time Deviations > 10%
    # FIX: Column is now 'duty_violation_flag'
    duty_violation = crew_duty_logs_df[crew_duty_logs_df['duty_violation_flag'] == True].copy()
    for _, row in duty_violation.iterrows():
        anomalies.append({
            'entity_id': row['crew_id'],
            'entity_type': 'crew',
            'timestamp': row['duty_start_time'],
            'anomaly_type': 'Crew Duty Time Deviation',
            'details': f"Crew duty {row['total_duty_hours']:.1f}h",
            'severity_score': (row['total_duty_hours'] - (row.total_duty_hours * 0.9)) * 10,
            'source': 'CREW'
        })
        
    return pd.DataFrame(anomalies)


def detect_maint_anomalies(maint_df, acars_df):
    anomalies = []
    
    # Rule: AOG Incidents
    # FIX: Columns are now 'tail_number' and 'event_date'
    if not maint_df.empty:
        aog = maint_df[maint_df['type'] == 'AOG'].copy()
        for _, row in aog.iterrows():
            anomalies.append({
                'entity_id': row['tail_number'],
                'entity_type': 'aircraft',
                'timestamp': row['event_date'],
                'anomaly_type': 'AOG Incident',
                'details': f"Aircraft {row['tail_number']} is AOG.",
                'severity_score': 100, 
                'source': 'MAINTENANCE'
            })
        
    # Rule: Frequent Fault Reports > 3 faults in 24 hours on same aircraft
    # FIX: Data now comes from ACARS FAULT messages
    if not acars_df.empty:
        faults = acars_df[acars_df['message_type'] == 'FAULT'].copy()
        if not faults.empty and 'timestamp' in faults.columns:
            faults = faults.sort_values(by='timestamp')
            # Check for sufficient data to roll
            if len(faults) > 1 and pd.api.types.is_datetime64_any_dtype(faults['timestamp']):
                try:
                    faults_24h = faults.groupby('tail_number').rolling('24h', on='timestamp')['acars_id'].count()
                    frequent_faults = faults_24h[faults_24h > 3].reset_index()
                    
                    if not frequent_faults.empty:
                        frequent_faults_events = pd.merge(frequent_faults, faults, on=['tail_number', 'timestamp'])
                        
                        for _, row in frequent_faults_events.iterrows():
                            anomalies.append({
                                'entity_id': row['tail_number'],
                                'entity_type': 'aircraft',
                                'timestamp': row['timestamp'],
                                'anomaly_type': 'Frequent Fault Reports',
                                'details': f"Aircraft {row['tail_number']} has {row['acars_id_x']} faults in 24h",
                                'severity_score': row['acars_id_x'] * 10,
                                'source': 'MAINTENANCE' # (Source is ACARS, but maps to MAINT)
                            })
                except Exception as e:
                    print(f"Warning: Could not calculate rolling faults. Error: {e}")
        
    return pd.DataFrame(anomalies)


def detect_weather_anomalies(weather_df):
    if weather_df.empty:
        return pd.DataFrame()
    anomalies = []
    
    # Rule: Severe Weather Alert Presence
    # FIX: Columns are now 'airport', 'event_date', 'event_type'
    for _, row in weather_df.iterrows():
        anomalies.append({
            'entity_id': row['airport'],
            'entity_type': 'airport',
            'timestamp': row['event_date'],
            'anomaly_type': 'Severe Weather Alert',
            'details': f"Alert at {row['airport']}: {row['event_type']} ({row['delay_impact_mins']} min impact)",
            'severity_score': row['delay_impact_mins'] / 2, # Scale severity
            'source': 'WEATHER'
        })
        
    return pd.DataFrame(anomalies)

def detect_aodb_anomalies(aodb_df):
    if aodb_df.empty:
        return pd.DataFrame()
    anomalies = []
    
    # Rule: Gate Occupancy Overrun
    # FIX: Columns are now 'event_type', 'timestamp', 'details'
    gate_overruns = aodb_df[aodb_df['event_type'] == 'Gate Occupancy Overrun'].copy()
    for _, row in gate_overruns.iterrows():
        anomalies.append({
            'entity_id': row['gate'],
            'entity_type': 'gate',
            'timestamp': row['timestamp'],
            'anomaly_type': 'Gate Occupancy Overrun',
            'details': row['details'],
            'severity_score': 15, # Simple score for now
            'source': 'AODB'
        })
        
    return pd.DataFrame(anomalies)


def detect_all_anomalies(data):
    """
    Master function to run all anomaly detectors.
    """
    print("Detecting all anomalies based on document logic...")
    
    empty_df = pd.DataFrame()
    
    all_anomalies = [
        detect_flifo_anomalies(data.get('flifo', empty_df)),
        detect_crew_anomalies(data.get('crew_duty_logs', empty_df)),
        detect_maint_anomalies(data.get('maintenance', empty_df), data.get('acars', empty_df)),
        detect_weather_anomalies(data.get('weather', empty_df)),
        detect_aodb_anomalies(data.get('aodb', empty_df))
    ]
    
    all_anomalies = [df for df in all_anomalies if not df.empty]
    
    if not all_anomalies:
        print("No anomalies detected.")
        return pd.DataFrame()

    # --- THIS IS THE FIX ---
    # Standardize all timestamps to tz-naive before concatenation
    for df in all_anomalies:
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            if df['timestamp'].dt.tz is not None:
                df['timestamp'] = df['timestamp'].dt.tz_convert(None)
    # --- END OF FIX ---

    combined = pd.concat(all_anomalies).sort_values(by='timestamp').reset_index(drop=True)
    print(f"Detected {len(combined)} total anomalies.")
    return combined