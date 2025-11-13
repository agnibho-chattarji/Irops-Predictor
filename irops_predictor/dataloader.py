# irops_predictor/dataloader.py
import pandas as pd
from .config import load_config

def load_all_data():
    """
    Loads all synthetic data CSVs into a dictionary of DataFrames.
    This version is aligned with the new generator's schema.
    """
    config = load_config()
    paths = config['data_paths']
    
    print("Loading data files (new schema)...")
    
    # Define all files and their date columns
    data_to_load = {
        'schedule': (paths['schedule'], ['scheduled_departure_time', 'scheduled_arrival_time']),
        'flifo': (paths['flifo'], ['scheduled_departure_time', 'actual_departure_time', 'scheduled_arrival_time', 'actual_arrival_time']),
        'crew_duty_logs': (paths['crew_duty_logs'], ['duty_start_time', 'duty_end_time']),
        'maintenance': (paths['maintenance'], ['event_date']),
        'weather': (paths['weather'], ['event_date']),
        'aodb': (paths['aodb'], ['timestamp']),
        'acars': (paths['acars'], ['timestamp']),
        'irops_labels': (paths['irops_labels'], ['timestamp'])
    }

    data = {}
    for name, (path, parse_dates) in data_to_load.items():
        try:
            data[name] = pd.read_csv(path, parse_dates=parse_dates)
        except FileNotFoundError:
            print(f"Warning: File not found {path}. Creating empty DataFrame.")
            data[name] = pd.DataFrame()
        except pd.errors.EmptyDataError:
            print(f"Warning: File is empty {path}. Creating empty DataFrame.")
            data[name] = pd.DataFrame()
        except ValueError as e:
            print(f"Warning: Could not parse dates for {path}. Loading without parsing.")
            try:
                data[name] = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                data[name] = pd.DataFrame()

    # --- THIS IS THE FIX ---
    # The new flifo.csv *already* has tail_number, crew_id, etc.
    # The merge is no longer needed and is causing the _x / _y conflict.
    # We will remove the merge operation completely.
    print("--- DATALOADER V5: Skipping redundant schedule merge. ---")
    # --- END OF FIX ---
            
    # Merge labels (y) into the flifo df for training
    if not data['flifo'].empty and not data['irops_labels'].empty:
        labels = data['irops_labels'][['flight_id', 'event_type']].drop_duplicates()
        data['flifo'] = pd.merge(
            data['flifo'],
            labels,
            on='flight_id',
            how='left'
        )
        # Fill non-IROPS flights with 'On-Time'
        data['flifo']['event_type'] = data['flifo']['event_type'].fillna('On-Time')

    print("Data loading complete.")
    return data