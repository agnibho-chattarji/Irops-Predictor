# run_passenger_context.py

import json
from datetime import datetime

import pandas as pd

from irops_predictor.config import load_config
from irops_predictor.dataloader import load_all_data
from irops_predictor.features.anomaly_detector import detect_all_anomalies
from irops_predictor.features.risk_scorer import build_feature_matrix


def normalize_label(x: str) -> str:
    """Normalize event types / predictions."""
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


def estimate_delay_window(row) -> tuple[int, int]:
    """
    Heuristic for expected delay window.
    Uses predicted label + risk_score, then folds in realized delay if present.
    """
    label = row["prediction"]
    risk = row.get("risk_score", 0.0)

    # Base range by label + risk
    if label == "On-Time":
        base = (0, 15)
    elif label == "Cancellation":
        base = (180, 999)  # effectively cancelled
    else:  # Delay
        if risk < 30:
            base = (20, 40)
        elif risk < 60:
            base = (40, 90)
        else:
            base = (90, 180)

    # Adjust for realized delay if we have it
    realized = row.get("delay_minutes")
    if pd.notna(realized) and realized > 0:
        low = max(base[0], int(realized))
        high = max(base[1], int(realized) + 20)
        return (low, high)

    return base


def compute_connection_times(itinerary: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure itinerary has:
      - scheduled_connection_time_mins
      - minimum_connection_time_mins
      - has_connection (True if pax has >1 segment in itinerary)
    """
    df = itinerary.copy()

    # If already present, nothing to do
    if (
        "scheduled_connection_time_mins" in df.columns
        and "minimum_connection_time_mins" in df.columns
        and "has_connection" in df.columns
    ):
        return df

    # Use existing connection_time_minutes from your schema
    if "connection_time_minutes" in df.columns:
        df["scheduled_connection_time_mins"] = df["connection_time_minutes"]
        # Simple default MCT; can be refined per-airport if needed
        df["minimum_connection_time_mins"] = 45.0

    # Mark passengers with >1 segment per itinerary as "has_connection"
    if "itinerary_id" in df.columns:
        group_cols = ["passenger_id", "itinerary_id"]
    else:
        group_cols = ["passenger_id"]

    if "segment_id" in df.columns:
        seg_counts = df.groupby(group_cols)["segment_id"].transform("count")
        df["has_connection"] = seg_counts > 1
    else:
        # Fallback: infer from connection time if present
        if "scheduled_connection_time_mins" in df.columns:
            df["has_connection"] = df["scheduled_connection_time_mins"].notna() & (
                df["scheduled_connection_time_mins"] > 0
            )
        else:
            df["has_connection"] = False

    return df


def compute_connection_risk(itin_row, expected_delay_high: int) -> str:
    """
    Very simple connection risk heuristic:
    if (connection_time - expected_delay_high) < MCT => high risk.
    """
    conn_time = itin_row.get("scheduled_connection_time_mins")
    mct = itin_row.get("minimum_connection_time_mins")

    if pd.isna(conn_time) or pd.isna(mct):
        return "unknown"

    remaining = conn_time - expected_delay_high
    if remaining < 0:
        return "high"
    elif remaining < 20:
        return "medium"
    else:
        return "low"


def is_high_value(loyalty_tier, cabin) -> bool:
    """Simple demo rule for high-value passengers."""
    # Normalize loyalty tier safely
    if isinstance(loyalty_tier, str):
        tier = loyalty_tier.strip().lower()
    else:
        tier = ""

    if tier in ("platinum", "gold"):
        return True

    # Normalize cabin safely
    if isinstance(cabin, str):
        cabin_code = cabin.strip().upper()
    else:
        cabin_code = ""

    if cabin_code in ("J", "F"):  # business / first
        return True

    return False


def derive_primary_cause(row) -> tuple[str | None, str | None, str | None]:
    """
    Look at risk_* columns and decide which source is dominant.
    Returns (primary_col_name, primary_category, human_summary).

    Logic:
      - Picks the max risk source as a base
      - Prefers WEATHER if it is "close" to the max (more intuitive narrative)
      - Falls back to category 'NONE' when there are no significant anomalies
    """
    cause_map = {
        "risk_weather": "WEATHER",
        "risk_maintenance": "MAINTENANCE",
        "risk_crew": "CREW",
        "risk_aodb": "AIRPORT",
        "risk_acars": "AIRCRAFT_SYSTEMS",
        "risk_flifo": "OPERATIONS",
    }

    scores: dict[str, float] = {}
    for col, category in cause_map.items():
        if col in row.index:
            try:
                scores[col] = float(row[col])
            except (TypeError, ValueError):
                scores[col] = 0.0

    if not scores:
        return None, "NONE", "No significant upstream anomalies detected in the lookback window."

    # Raw max
    primary_col = max(scores, key=scores.get)
    max_score = scores[primary_col]

    # If everything is zero or negative, treat as no cause
    if max_score <= 0:
        return None, "NONE", "No significant upstream anomalies detected in the lookback window."

    primary_category = cause_map[primary_col]

    # WEATHER tie-break: if weather is close to the max, prefer WEATHER
    weather_score = scores.get("risk_weather", 0.0)
    if weather_score > 0 and weather_score >= 0.7 * max_score:
        primary_col = "risk_weather"
        primary_category = "WEATHER"
        max_score = weather_score

    # Human summaries per category
    if primary_category == "WEATHER":
        summary = (
            "Weather conditions (e.g. storms, low visibility or flow restrictions) "
            "are the main driver of the predicted disruption."
        )
    elif primary_category == "MAINTENANCE":
        summary = (
            "Recent or ongoing maintenance activity on this aircraft is the main driver "
            "of the predicted disruption."
        )
    elif primary_category == "CREW":
        summary = (
            "Crew duty or rest constraints are the primary driver of the predicted disruption."
        )
    elif primary_category == "AIRPORT":
        summary = (
            "Airport resource constraints (gates, congestion, or ground handling delays) "
            "are the main driver of the predicted disruption."
        )
    elif primary_category == "AIRCRAFT_SYSTEMS":
        summary = (
            "Recent aircraft system fault messages (ACARS) are the main driver "
            "of the predicted disruption."
        )
    elif primary_category == "OPERATIONS":
        summary = (
            "Recent schedule performance and operational history suggest a higher "
            "risk of delay for this flight."
        )
    else:
        summary = "No significant upstream anomalies detected in the lookback window."

    return primary_col, primary_category, summary


def main():
    print("=== Building Passenger IROPS Context for Communicator ===")

    # 1. Load config & flight-level predictions
    cfg = load_config()
    paths = cfg["data_paths"]

    preds = pd.read_csv("irops_predictions.csv")
    if preds.empty:
        print("No predictions found in irops_predictions.csv. Run run_predictions.py first.")
        return
    preds["prediction"] = preds["prediction"].map(normalize_label)

    # 2. Load all operational data (for flifo, schedule, anomalies, risk)
    print("Loading full operational data for risk breakdown and tail history...")
    data_full = load_all_data()
    flifo_full = data_full.get("flifo")
    if flifo_full is None or flifo_full.empty:
        raise ValueError("FLIFO data is missing or empty in load_all_data().")

    anomalies_df = detect_all_anomalies(data_full)
    print(f"Detected {len(anomalies_df)} total anomalies.")
    risk_X, _ = build_feature_matrix(flifo_full, anomalies_df)
    risk_X = risk_X.reset_index()  # flight_id as column

    # Merge risk components into predictions
    preds = preds.merge(risk_X, on="flight_id", how="left")

    # 2a. Bring in flight_number from schedule (flifo has no flight_number)
    schedule_df = data_full.get("schedule")
    if schedule_df is not None and not schedule_df.empty and "flight_number" in schedule_df.columns:
        schedule_short = schedule_df[["flight_id", "flight_number"]].drop_duplicates()
        preds = preds.merge(schedule_short, on="flight_id", how="left")

    # 2b. Tail history & realized delay from FLIFO
    # flifo schema:
    # flight_id, tail_number, crew_id, origin_airport, dest_airport,
    # scheduled_departure_time, actual_departure_time,
    # scheduled_arrival_time, actual_arrival_time,
    # flight_status, delay_reason_code, delay_minutes,
    # origin_gate, dest_gate

    flifo_tail = flifo_full[
        [
            "flight_id",
            "tail_number",
            "origin_airport",
            "dest_airport",
            "scheduled_departure_time",
            "scheduled_arrival_time",
            "delay_minutes",
        ]
    ].copy()

    flifo_tail["scheduled_departure_time"] = pd.to_datetime(
        flifo_tail["scheduled_departure_time"]
    )
    flifo_tail["scheduled_arrival_time"] = pd.to_datetime(
        flifo_tail["scheduled_arrival_time"]
    )

    flifo_tail = flifo_tail.sort_values(["tail_number", "scheduled_departure_time"])

    flifo_tail["tail_prev_delay_minutes"] = (
        flifo_tail.groupby("tail_number")["delay_minutes"].shift(1)
    )

    flifo_tail["tail_avg_delay_last_3"] = (
        flifo_tail.groupby("tail_number")["delay_minutes"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .shift(1)
    )

    preds = preds.merge(
        flifo_tail[
            [
                "flight_id",
                "origin_airport",
                "dest_airport",
                "scheduled_departure_time",
                "scheduled_arrival_time",
                "delay_minutes",
                "tail_prev_delay_minutes",
                "tail_avg_delay_last_3",
            ]
        ],
        on="flight_id",
        how="left",
    )

    # 3. Load passenger-related tables
    itin_path = paths.get("itinerary")
    pax_path = paths.get("passenger")
    loy_path = paths.get("loyalty")

    if not itin_path or not pax_path or not loy_path:
        print("itinerary / passenger / loyalty paths missing in predictor_config.yaml")
        return

    itinerary = pd.read_csv(itin_path)
    passengers = pd.read_csv(pax_path)
    loyalty = pd.read_csv(loy_path)

    # Ensure connection times + has_connection flag exist
    itinerary = compute_connection_times(itinerary)

    # Normalize loyalty column naming: tier_level -> loyalty_tier
    if "loyalty_tier" not in loyalty.columns:
        for cand in ["tier_level", "tier", "status", "loyalty_status"]:
            if cand in loyalty.columns:
                loyalty = loyalty.rename(columns={cand: "loyalty_tier"})
                break

    #  Optionally: ensure no NaNs in loyalty_tier for demo
    if "loyalty_tier" in loyalty.columns:
        loyalty["loyalty_tier"] = loyalty["loyalty_tier"].fillna("None")

    # Optional: SSR table, if you have it
    ssr = None
    ssr_path = paths.get("ssr")
    if ssr_path:
        try:
            ssr = pd.read_csv(ssr_path)
        except FileNotFoundError:
            print(f"Warning: SSR file {ssr_path} not found. Continuing without SSR.")
        except pd.errors.EmptyDataError:
            print(f"Warning: SSR file {ssr_path} is empty. Continuing without SSR.")

    # 4. Merge predictions + risk + tail history with itinerary on flight_id
    if "flight_id" not in itinerary.columns:
        raise ValueError("itinerary.csv must contain a 'flight_id' column.")

    merged = itinerary.merge(
        preds,
        on="flight_id",
        how="left",
        suffixes=("", "_pred"),
    )

    # 5. Attach passenger and loyalty info
    if "passenger_id" not in merged.columns or "passenger_id" not in passengers.columns:
        raise ValueError("Both itinerary.csv and passenger.csv must contain 'passenger_id'.")

    merged = merged.merge(
        passengers,
        on="passenger_id",
        how="left",
        suffixes=("", "_pax"),
    )

    merged = merged.merge(
        loyalty,
        on="passenger_id",
        how="left",
        suffixes=("", "_loy"),
    )

    # Ensure merged loyalty_tier has no NaNs
    if "loyalty_tier" in merged.columns:
        merged["loyalty_tier"] = merged["loyalty_tier"].fillna("None")

    # Attach SSR if available
    if ssr is not None and not ssr.empty and "segment_id" in ssr.columns:
        merged = merged.merge(
            ssr[["segment_id", "ssr_code"]],
            on="segment_id",
            how="left",
        )

    # 6. Build passenger-level context
    context_rows = []
    flat_rows = []

    for _, row in merged.iterrows():
        flight_id = row["flight_id"]
        flight_number = row.get("flight_number")

        # Prefer FLIFO origin/dest
        origin = (
            row.get("origin_airport")
            or row.get("from_airport")
        )
        destination = (
            row.get("dest_airport")
            or row.get("to_airport")
        )

        # Times (from FLIFO)
        sched_dep = pd.to_datetime(row.get("scheduled_departure_time"))
        sched_arr = pd.to_datetime(row.get("scheduled_arrival_time"))

        prediction = row["prediction"]
        probability = float(row["probability"])
        risk_score = float(row.get("risk_score", 0.0))
        realized_delay = row.get("delay_minutes")

        delay_low, delay_high = estimate_delay_window(row)

        tail_prev_delay = row.get("tail_prev_delay_minutes")
        tail_avg_delay = row.get("tail_avg_delay_last_3")

        # Primary cause
        _, primary_cause_category, primary_cause_summary = derive_primary_cause(row)

        # Passenger info
        pax_id = row.get("passenger_id")
        full_name = row.get("full_name")
        loyalty_tier = row.get("loyalty_tier")
        cabin = row.get("cabin") if "cabin" in row else row.get("fare_class")

        high_value = is_high_value(loyalty_tier, cabin)

        # SSRs
        ssr_codes = []
        if "ssr_code" in row and isinstance(row["ssr_code"], str):
            ssr_codes = [
                c.strip()
                for c in (row["ssr_code"].split(",") if "," in row["ssr_code"] else [row["ssr_code"]])
                if c.strip()
            ]

        special_needs_summary = None
        if ssr_codes:
            special_needs_summary = f"Passenger has SSR codes: {', '.join(ssr_codes)}."

        # Connection flags
        has_connection = False
        if "has_connection" in row:
            val = row.get("has_connection")
            if pd.notna(val):
                has_connection = bool(val)

        # Connection risk only meaningful if there *is* a connection
        if has_connection:
            connection_risk = compute_connection_risk(row, delay_high)
            is_connection_at_risk = connection_risk in ("medium", "high")
        else:
            connection_risk = None
            is_connection_at_risk = False

        ctx = {
            "flight_summary": {
                "flight_id": flight_id,
                "flight_number": flight_number,
                "origin": origin,
                "destination": destination,
                "scheduled_departure_time": sched_dep.isoformat() if not pd.isna(sched_dep) else None,
                "scheduled_arrival_time": sched_arr.isoformat() if not pd.isna(sched_arr) else None,
                "predicted_outcome": prediction,
                "predicted_probability": round(probability, 4),
                "disruption_probability": row.get("disruption_probability"),
                "expected_delay_minutes_low": delay_low,
                "expected_delay_minutes_high": delay_high,
                "current_realized_delay_minutes": int(realized_delay) if pd.notna(realized_delay) else 0,
                "tail_prev_delay_minutes": int(tail_prev_delay) if pd.notna(tail_prev_delay) else None,
                "tail_avg_delay_last_3": float(tail_avg_delay) if pd.notna(tail_avg_delay) else None,
                "primary_cause_category": primary_cause_category,
                "primary_cause_human_summary": primary_cause_summary,
            },
            "passenger_profile": {
                "passenger_id": pax_id,
                "full_name": full_name,
                "age_band": row.get("age_band"),  # only if you have it
                "loyalty_tier": loyalty_tier,
                "cabin": cabin,
                "is_high_value": high_value,
                "ssr_codes": ssr_codes,
                "special_needs_summary": special_needs_summary,
                "preferred_language": "en",
            },
            "itinerary_context": {
                "itinerary_id": row.get("itinerary_id"),
                "segment_id": row.get("segment_id"),
                "from_airport": origin,
                "to_airport": destination,
                "scheduled_departure": sched_dep.isoformat() if not pd.isna(sched_dep) else None,
                "scheduled_arrival": sched_arr.isoformat() if not pd.isna(sched_arr) else None,
                "scheduled_connection_time_mins": row.get("scheduled_connection_time_mins"),
                "minimum_connection_time_mins": row.get("minimum_connection_time_mins"),
                "connection_risk": connection_risk,
                "is_connection_at_risk": is_connection_at_risk,
                "has_connection": has_connection,
            },
            "model_explanation": {
                "risk_score": risk_score,
                "class_probabilities": row.get("class_probabilities"),
                "triggering_factors": row.get("triggering_factors"),
            },
            "compensation_and_service": {
                "eligible_for_compensation": None,
                "compensation_type": None,
                "compensation_reason": None,
                "service_entitlements": {
                    "offer_meal_voucher": None,
                    "offer_hotel": None,
                    "rebook_without_fee": None,
                },
            },
            "operational_recommendation": {
                "recommended_handling_action": None,
                "urgency_level": None,
                "channel_priority": None,
                "internal_notes_for_agent": None,
            },
            "llm_guidance": {
                "tone": "apologetic_reassuring",
                "audience": "customer",
                "avoid_technical_codes": True,
                "message_goals": [
                    "Explain the disruption in plain language.",
                    "Set realistic expectations on timing.",
                    "Mention any special assistance or entitlements clearly.",
                ],
            },
        }

        context_rows.append(ctx)

        flat_rows.append({
            "flight_id": flight_id,
            "flight_number": flight_number,
            "passenger_id": pax_id,
            "full_name": full_name,
            "predicted_outcome": prediction,
            "predicted_probability": round(probability, 4),
            "expected_delay_low": delay_low,
            "expected_delay_high": delay_high,
            "current_realized_delay": int(realized_delay) if pd.notna(realized_delay) else 0,
            "tail_prev_delay": int(tail_prev_delay) if pd.notna(tail_prev_delay) else None,
            "tail_avg_delay_last_3": float(tail_avg_delay) if pd.notna(tail_avg_delay) else None,
            "primary_cause_category": primary_cause_category,
            "loyalty_tier": loyalty_tier,
            "is_high_value": high_value,
            "connection_risk": connection_risk,
            "is_connection_at_risk": is_connection_at_risk,
            "has_connection": has_connection,
        })

    print(f"Built context for {len(context_rows)} passenger-flight records.")

    ts = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    json_path = f"irops_passenger_context_{ts}.json"
    csv_path = f"irops_passenger_context_{ts}.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(context_rows, f, indent=2, ensure_ascii=False)

    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)

    print(f"Saved passenger-level IROPS context to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
