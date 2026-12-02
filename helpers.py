"""Helper utilities for formatting, status badges, and artifact loading."""

from __future__ import annotations

from typing import Any

import joblib
import pandas as pd
import streamlit as st

import config
import scheme_matcher


def format_inr(amount: float | int | None) -> str:
    """Format an amount in Indian Rupees (INR)."""
    if amount is None or pd.isna(amount):
        return "N/A"
    return f"₹{amount:,.0f}"


def status_badge_html(status: str) -> str:
    """Return a styled HTML status pill for scheme eligibility."""
    if status == scheme_matcher.STATUS_ELIGIBLE:
        bg, fg, border = "rgba(16, 185, 129, 0.16)", "#34D399", "#10B981"
    elif status == scheme_matcher.STATUS_NOT_ELIGIBLE:
        bg, fg, border = "rgba(239, 68, 68, 0.16)", "#F87171", "#EF4444"
    else:
        bg, fg, border = "rgba(245, 158, 11, 0.16)", "#FBBF24", "#F59E0B"

    return (
        f'<span style="background:{bg};color:{fg};border:1px solid {border};'
        f'padding:3px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;'
        f'display:inline-block;">{status}</span>'
    )


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes for Streamlit download buttons."""
    return df.to_csv(index=False).encode("utf-8")


@st.cache_resource(show_spinner="Loading trained ML pipeline and model...")
def load_ml_resources() -> dict[str, Any]:
    """Load persisted preprocessing pipeline, K-Means model, and evaluation artifacts."""
    missing = [
        p
        for p in (config.PIPELINE_PATH, config.KMEANS_MODEL_PATH, config.MODEL_ARTIFACTS_PATH)
        if not p.exists()
    ]
    if missing:
        import model

        model.run_training_pipeline(
            n_clusters=config.DEFAULT_N_CLUSTERS,
            regenerate_data=not config.DATA_PATH.exists(),
        )

    pipeline = joblib.load(config.PIPELINE_PATH)
    kmeans = joblib.load(config.KMEANS_MODEL_PATH)
    artifacts = joblib.load(config.MODEL_ARTIFACTS_PATH)
    return {
        "pipeline": pipeline,
        "kmeans": kmeans,
        "artifacts": artifacts,
    }


@st.cache_data(show_spinner="Evaluating scheme eligibility across beneficiaries...")
def compute_batch_scheme_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cached batch evaluation of all 5 schemes across the dataset."""
    return scheme_matcher.batch_evaluate_summary(df)
