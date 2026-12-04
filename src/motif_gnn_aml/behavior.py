"""Causal chronological behavioral profiling with zero future lookahead."""

from collections import deque
from datetime import timedelta

import numpy as np
import pandas as pd


def score_transaction_behavior(
    tx_row: dict,
    history_baseline: dict,
    recent_burst_count: int = 0,
) -> dict:
    """Score a single transaction strictly against prior historical baseline."""
    amt = float(tx_row["amount"])
    dest = str(tx_row["destination_account"])
    ts = pd.to_datetime(tx_row["timestamp"])
    hour = ts.hour

    avg_amt = max(1.0, history_baseline.get("avg_amount", 1_000_000.0))
    amount_ratio = amt / avg_amt
    amount_anomaly = 0.0 if amount_ratio <= 1.0 else min(1.0, (amount_ratio - 1.0) / 10.0)

    common_hours = history_baseline.get("common_hours", set())
    if hour in {23, 0, 1, 2, 3, 4}:
        time_anomaly = 1.0
    elif hour not in common_hours:
        time_anomaly = 0.5
    else:
        time_anomaly = 0.0

    known_recipients = history_baseline.get("known_recipients", set())
    is_new_recipient = dest not in known_recipients
    new_recipient_signal = 1.0 if is_new_recipient else 0.0
    burst_signal = min(1.0, max(0, recent_burst_count) / 4.0)

    composite = min(
        1.0,
        amount_anomaly * 0.45
        + time_anomaly * 0.20
        + new_recipient_signal * 0.25
        + burst_signal * 0.10,
    )

    return {
        "amount_ratio": round(amount_ratio, 2),
        "amount_anomaly": round(amount_anomaly, 4),
        "time_anomaly": round(time_anomaly, 4),
        "new_recipient_signal": round(new_recipient_signal, 4),
        "burst_signal": round(burst_signal, 4),
        "is_new_recipient": is_new_recipient,
        "hour": hour,
        "behavior_score": round(composite, 4),
    }


def compute_all_behavior_scores(
    transactions_df: pd.DataFrame,
    accounts_df: pd.DataFrame,
) -> dict[str, dict]:
    """Compute causal behavioral anomaly scores in chronological order.

    For any transaction at time t, only statistics from transactions strictly prior
    to t are visible. Ground-truth labels are never accessed.
    """
    df_sorted = transactions_df.copy()
    df_sorted["timestamp_dt"] = pd.to_datetime(df_sorted["timestamp"])
    df_sorted = df_sorted.sort_values(by="timestamp_dt").reset_index(drop=True)

    has_income = "monthly_income" in accounts_df.columns
    income_map = (
        dict(zip(accounts_df["account_id"].astype(str), accounts_df["monthly_income"]))
        if has_income
        else {}
    )

    default_hours = {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}
    running_state: dict[str, dict] = {}
    for acc_raw in accounts_df["account_id"]:
        acc_id = str(acc_raw)
        inc = income_map.get(acc_id)
        inc_val = float(inc) if inc is not None and pd.notna(inc) and float(inc) > 0 else 10_000_000.0
        running_state[acc_id] = {
            "sum_amount": 0.0,
            "count": 0,
            "hour_counts": {},
            "recent_ts": deque(),
            "recipients": set(),
            "max_score": 0.0,
            "max_ratio": 1.0,
            "anomalous_count": 0,
            "top_details": None,
            "fallback_avg": max(1_000_000.0, inc_val * 0.10),
        }

    one_hour = timedelta(hours=1)
    for row in df_sorted.itertuples(index=False):
        src = str(row.source_account)
        dest = str(row.destination_account)
        amt = float(row.amount)
        ts = row.timestamp_dt

        state = running_state.get(src)
        if state is not None:
            if state["count"] > 0:
                avg_amt = state["sum_amount"] / state["count"]
                top_hours = {
                    h
                    for h, _ in sorted(
                        state["hour_counts"].items(), key=lambda kv: kv[1], reverse=True
                    )[:4]
                }
            else:
                avg_amt = state["fallback_avg"]
                top_hours = default_hours

            while state["recent_ts"] and (ts - state["recent_ts"][0]) > one_hour:
                state["recent_ts"].popleft()
            burst_count = len(state["recent_ts"])

            baseline_view = {
                "avg_amount": avg_amt,
                "common_hours": top_hours,
                "known_recipients": state["recipients"],
            }
            score_res = score_transaction_behavior(
                {"amount": amt, "destination_account": dest, "timestamp": ts},
                baseline_view,
                recent_burst_count=burst_count,
            )
            tx_score = score_res["behavior_score"]

            if tx_score > state["max_score"]:
                state["max_score"] = tx_score
                state["max_ratio"] = score_res["amount_ratio"]
                state["top_details"] = score_res
            if tx_score >= 0.40:
                state["anomalous_count"] += 1

            state["sum_amount"] += amt
            state["count"] += 1
            state["hour_counts"][ts.hour] = state["hour_counts"].get(ts.hour, 0) + 1
            state["recent_ts"].append(ts)
            state["recipients"].add(dest)

        dest_state = running_state.get(dest)
        if dest_state is not None:
            dest_ratio = amt / max(1.0, dest_state["fallback_avg"])
            if dest_ratio > 3.0:
                dest_anomaly = min(1.0, (dest_ratio - 1.0) / 10.0)
                is_night = ts.hour in {22, 23, 0, 1, 2, 3, 4}
                in_score = min(1.0, dest_anomaly * 0.70 + (0.30 if is_night else 0.0))
                if in_score > dest_state["max_score"]:
                    dest_state["max_score"] = in_score
                    dest_state["max_ratio"] = round(dest_ratio, 2)
                    dest_state["top_details"] = {
                        "amount_ratio": round(dest_ratio, 2),
                        "amount_anomaly": round(dest_anomaly, 4),
                        "time_anomaly": 1.0 if is_night else 0.0,
                        "new_recipient_signal": 0.0,
                        "burst_signal": 0.0,
                        "is_new_recipient": False,
                        "is_incoming_spike": True,
                        "hour": ts.hour,
                        "behavior_score": round(in_score, 4),
                    }
                if in_score >= 0.40:
                    dest_state["anomalous_count"] += 1

    results = {}
    for acc_raw in accounts_df["account_id"]:
        acc_id = str(acc_raw)
        st = running_state.get(acc_id)
        if st and st["top_details"]:
            results[acc_id] = {
                "behavior_score": round(st["max_score"], 4),
                "max_amount_ratio": round(st["max_ratio"], 2),
                "anomalous_tx_count": st["anomalous_count"],
                "top_anomaly_details": st["top_details"],
            }
        else:
            results[acc_id] = {
                "behavior_score": 0.0,
                "max_amount_ratio": 1.0,
                "anomalous_tx_count": 0,
                "top_anomaly_details": None,
            }

    return results
