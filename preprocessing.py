"""Feature engineering, preprocessing pipelines, and input validation for SchemeMatch."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

import config


class SocioEconomicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive orthogonal socio-economic features and remove collinear raw expenditure."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> "SocioEconomicFeatureEngineer":
        self.medians_ = {
            col: float(pd.to_numeric(X[col], errors="coerce").median())
            for col in config.NUMERICAL_FEATURES
        }
        self.modes_ = {
            col: str(X[col].dropna().mode().iloc[0]) if not X[col].dropna().empty else "Missing"
            for col in config.CORE_CATEGORICAL_FEATURES
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        for col, med in self.medians_.items():
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(med)
        for col, mode_val in self.modes_.items():
            df[col] = df[col].fillna(mode_val).astype(str)

        df["Log_Annual_Income"] = np.log1p(np.maximum(df["Annual_Income"], 0.0))
        per_capita = df["Annual_Income"] / np.maximum(df["Family_Size"], 1.0)
        df["Log_Per_Capita_Income"] = np.log1p(np.maximum(per_capita, 0.0))
        df["Expenditure_Income_Ratio"] = np.clip(
            (df["Monthly_Expenditure"] * 12.0) / np.maximum(df["Annual_Income"], 12_000.0),
            0.1,
            2.0,
        )
        df["Log_Land_Ownership"] = np.log1p(np.maximum(df["Land_Ownership"], 0.0))
        return df[config.CORE_NUMERICAL_FEATURES + config.CORE_CATEGORICAL_FEATURES]


def _scale_cat_block(X: np.ndarray, weight: float = 0.55) -> np.ndarray:
    return X * weight


def build_baseline_61_pipeline() -> ColumnTransformer:
    """Original 61-feature pipeline (all raw numerical + all 9 categorical) for ablation comparison."""
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, config.NUMERICAL_FEATURES),
            ("cat", cat_pipe, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_core_pipeline(
    scaler_type: str = "standard",
    cat_weight: float = 1.0,
) -> Pipeline:
    """Build feature-engineered pipeline excluding sensitive/geographic attributes and collinear expenditure."""
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    cat_steps: list[tuple[str, Any]] = [
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    if cat_weight != 1.0:
        cat_steps.append(("weight", FunctionTransformer(_scale_cat_block, kw_args={"weight": cat_weight})))

    ct = ColumnTransformer(
        transformers=[
            ("num", scaler, config.CORE_NUMERICAL_FEATURES),
            ("cat", Pipeline(cat_steps), config.CORE_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("engineer", SocioEconomicFeatureEngineer()),
            ("preprocess", ct),
        ]
    )


def build_preprocessing_pipeline() -> Pipeline:
    """Primary production preprocessing pipeline (core engineered features + balanced categorical weighting)."""
    return build_core_pipeline(scaler_type="standard", cat_weight=0.55)


def fit_and_save_pipeline(df: pd.DataFrame) -> tuple[Pipeline, np.ndarray]:
    """Fit primary preprocessing pipeline on DataFrame, transform features, and persist to disk."""
    pipeline = build_preprocessing_pipeline()
    X_transformed = pipeline.fit_transform(df)

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, config.PIPELINE_PATH)
    return pipeline, X_transformed


def load_preprocessing_pipeline() -> Pipeline:
    """Load persisted preprocessing pipeline."""
    return joblib.load(config.PIPELINE_PATH)


def transform_applicant(pipeline: Any, applicant_data: dict[str, Any] | pd.DataFrame) -> np.ndarray:
    """Transform a single applicant dict or DataFrame using the fitted pipeline."""
    if isinstance(applicant_data, dict):
        row = {col: applicant_data.get(col) for col in config.NUMERICAL_FEATURES + config.CATEGORICAL_FEATURES}
        df_in = pd.DataFrame([row])
    else:
        df_in = applicant_data[config.NUMERICAL_FEATURES + config.CATEGORICAL_FEATURES].copy()
    return pipeline.transform(df_in)


def validate_applicant_input(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate form inputs for a new applicant before inference."""
    errors: list[str] = []

    age = data.get("Age")
    if age is None or not (config.MIN_AGE <= float(age) <= config.MAX_AGE):
        errors.append(f"Age must be between {config.MIN_AGE} and {config.MAX_AGE}.")

    income = data.get("Annual_Income")
    if income is None or not (config.MIN_INCOME <= float(income) <= config.MAX_INCOME):
        errors.append(f"Annual Income must be between ₹{config.MIN_INCOME:,} and ₹{config.MAX_INCOME:,}.")

    family_size = data.get("Family_Size")
    if family_size is None or not (config.MIN_FAMILY_SIZE <= int(family_size) <= config.MAX_FAMILY_SIZE):
        errors.append(f"Family Size must be between {config.MIN_FAMILY_SIZE} and {config.MAX_FAMILY_SIZE}.")

    exp = data.get("Monthly_Expenditure")
    if exp is None or not (config.MIN_EXPENDITURE <= float(exp) <= config.MAX_EXPENDITURE):
        errors.append(f"Monthly Expenditure must be between ₹{config.MIN_EXPENDITURE:,} and ₹{config.MAX_EXPENDITURE:,}.")

    land = data.get("Land_Ownership")
    if land is None or not (config.MIN_LAND <= float(land) <= config.MAX_LAND):
        errors.append(f"Land Ownership must be between {config.MIN_LAND} and {config.MAX_LAND} acres.")

    required_cats = [
        "Gender", "Occupation", "Education", "State", "District",
        "Residence_Type", "Disability_Status", "Housing_Type",
        "Employment_Status", "Social_Category",
    ]
    for col in required_cats:
        if not data.get(col):
            errors.append(f"{col.replace('_', ' ')} is required.")

    return len(errors) == 0, errors
