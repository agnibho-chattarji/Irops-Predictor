# run_predictions.py

import pandas as pd
from irops_predictor.dataloader import load_all_data
from irops_predictor.features.anomaly_detector import detect_all_anomalies
from irops_predictor.model.predict import generate_irops_output

def main():
    print("=== IROPS Batch Prediction on Test Data ===")
    
    # 1. Load data using your existing dataloader
    data = load_all_data()
    flifo_df = data.get("flifo")
    if flifo_df is None or flifo_df.empty:
        print("No FLIFO data found. Check predictor_config.yaml paths.")
        return

    # 2. Detect anomalies using your Phase 1 logic
    anomalies_df = detect_all_anomalies(data)

    # 3. Generate IROPS outputs per flight
    results = []
    for flight_id, flight_rows in flifo_df.groupby("flight_id"):
        try:
            output = generate_irops_output(flight_id, flight_rows, anomalies_df)
            if output is not None:
                results.append(output)
        except Exception as e:
            print(f"[{flight_id}] Error during prediction: {e}")

    print(f"Generated {len(results)} IROPS predictions.")

    # 4. Save to JSON and CSV for inspection
    if results:
        out_df = pd.DataFrame(results)
        out_df.to_json("irops_predictions.json", orient="records", indent=2)
        out_df.to_csv("irops_predictions.csv", index=False)
        print("Saved predictions to irops_predictions.json and irops_predictions.csv")

if __name__ == "__main__":
    main()
