# evaluate_predictions.py

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from irops_predictor.dataloader import load_all_data


def normalize_event_type(x: str) -> str:
    """Normalize label strings so train / predict / eval all agree."""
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


def main():
    print("=== Evaluating IROPS Predictor on Full Flight Set ===")

    # 1. Load model predictions
    preds_path = "irops_predictions.csv"
    preds = pd.read_csv(preds_path)
    if preds.empty:
        print(f"No predictions found in {preds_path}")
        return

    # 2. Load data (this gives us flifo with event_type already merged & On-Time filled)
    data = load_all_data()
    flifo_df = data.get("flifo")
    if flifo_df is None or flifo_df.empty:
        print("FLIFO data missing or empty. Check predictor_config.yaml.")
        return

    if "flight_id" not in flifo_df.columns or "event_type" not in flifo_df.columns:
        raise ValueError("flifo.csv must contain 'flight_id' and 'event_type' columns.")

    # Ground truth per flight from flifo
    truth = flifo_df[["flight_id", "event_type"]].drop_duplicates()

    # 3. Join predictions with ground truth on flight_id
    merged = preds.merge(truth, on="flight_id", how="inner", suffixes=("_pred", "_true"))
    if merged.empty:
        print("No overlapping flights between predictions and flifo. Check flight_id values.")
        return

    print(f"Matched {len(merged)} flights with both prediction and ground truth.")

    # 4. Normalize labels on both sides
    y_true = merged["event_type"].astype(str).map(normalize_event_type)
    y_pred = merged["prediction"].astype(str).map(normalize_event_type)

    # 5. Compute metrics
    labels_sorted = sorted(set(y_true.unique()) | set(y_pred.unique()))

    print("\n--- Overall Accuracy ---")
    acc = accuracy_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f}")

    print("\n--- Classification Report ---")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels_sorted,
            target_names=labels_sorted,
            zero_division=0,  # avoid warnings for rare/absent labels
        )
    )

    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{l}" for l in labels_sorted],
        columns=[f"pred_{l}" for l in labels_sorted],
    )
    print(cm_df.to_string())

    # 6. Save merged eval file for deeper analysis
    merged_eval = merged.copy()
    merged_eval["y_true"] = y_true
    merged_eval["y_pred"] = y_pred
    merged_eval.to_csv("irops_eval_merged_full.csv", index=False)
    print("\nSaved merged evaluation data to irops_eval_merged_full.csv")


if __name__ == "__main__":
    main()
