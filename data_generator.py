"""Synthetic beneficiary dataset generator for SchemeMatch (SIH26192).

Generates 5,000 SYNTHETIC applicant records with realistic socio-economic
correlations:
- Occupation tightly coupled with Employment_Status.
- Farmer occupation tightly coupled with Land_Ownership (> 0 acres).
- Rural residence correlated with occupation, land, and housing type.
- Log-normal income distributions and income/family-size-driven expenditure.
- Controlled missing values (~2%) in select columns for preprocessing demonstration.
- Uses "No Disability" (never "None") to prevent CSV NaN misparsing.

Never represents real government beneficiaries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def _weighted_choice(rng: np.random.Generator, options: list[str], probs: list[float], size: int) -> np.ndarray:
    p = np.array(probs, dtype=float)
    p = p / p.sum()
    return rng.choice(options, size=size, p=p)


def generate_synthetic_dataset(
    n_records: int = config.N_SYNTHETIC_RECORDS,
    seed: int = config.RANDOM_STATE,
    save: bool = True,
) -> pd.DataFrame:
    """Generate 5,000 realistic, correlated synthetic beneficiary records."""
    rng = np.random.default_rng(seed)

    archetype_probs = [0.24, 0.22, 0.18, 0.16, 0.10, 0.10]
    archetypes = rng.choice(
        [
            "rural_agri_smallholder",
            "rural_low_income_wage",
            "urban_informal_worker",
            "middle_income_employed",
            "elderly_vulnerable",
            "youth_unemployed",
        ],
        size=n_records,
        p=archetype_probs,
    )

    state_probs = [0.16, 0.11, 0.12, 0.09, 0.09, 0.08, 0.07, 0.07, 0.06, 0.06, 0.05, 0.04]

    rows = []
    for idx, arch in enumerate(archetypes, start=1):
        applicant_id = f"SYN-SM-{idx:05d}"
        state = str(_weighted_choice(rng, config.STATES, state_probs, 1)[0])
        district = str(rng.choice(config.STATE_DISTRICTS[state]))
        gender = str(_weighted_choice(rng, config.GENDERS, [0.51, 0.48, 0.01], 1)[0])

        if arch == "rural_agri_smallholder":
            age = int(np.clip(rng.normal(44, 10.5), 22, 72))
            residence = "Rural"
            occupation = str(_weighted_choice(rng, ["Farmer", "Agricultural Laborer"], [0.78, 0.22], 1)[0])
            employment = "Self-Employed" if occupation == "Farmer" else "Daily Wage"
            education = str(_weighted_choice(
                rng, config.EDUCATION_LEVELS, [0.18, 0.30, 0.32, 0.14, 0.05, 0.01], 1
            )[0])
            family_size = int(np.clip(rng.poisson(4.6) + 1, 2, 10))
            if occupation == "Farmer":
                land = round(float(np.clip(rng.gamma(2.2, 0.95) + 0.25, 0.25, 6.5)), 2)
            else:
                land = round(float(rng.choice([0.0, 0.0, rng.uniform(0.1, 0.6)])), 2)
            base_inc = rng.lognormal(mean=np.log(95_000), sigma=0.30) + land * 14_000
            income = int(np.clip(base_inc, 38_000, 280_000))
            housing = str(_weighted_choice(rng, ["Kutcha", "Semi-Pucca", "Pucca"], [0.40, 0.45, 0.15], 1)[0])
            disability = str(_weighted_choice(rng, config.DISABILITY_STATUSES, [0.94, 0.03, 0.01, 0.01, 0.01], 1)[0])
            social = str(_weighted_choice(rng, config.SOCIAL_CATEGORIES, [0.18, 0.44, 0.22, 0.12, 0.04], 1)[0])
            exp_ratio = rng.uniform(0.65, 0.88)

        elif arch == "rural_low_income_wage":
            age = int(np.clip(rng.normal(38, 11.5), 19, 65))
            residence = "Rural"
            occupation = str(_weighted_choice(
                rng, ["Daily Wage Laborer", "Agricultural Laborer", "Domestic / Service Worker", "Unemployed"],
                [0.46, 0.30, 0.14, 0.10], 1
            )[0])
            employment = "Unemployed" if occupation == "Unemployed" else "Daily Wage"
            education = str(_weighted_choice(
                rng, config.EDUCATION_LEVELS, [0.36, 0.34, 0.21, 0.07, 0.02, 0.00], 1
            )[0])
            family_size = int(np.clip(rng.poisson(4.4) + 1, 2, 11))
            land = round(float(rng.choice([0.0, 0.0, 0.0, 0.0, rng.uniform(0.05, 0.25)])), 2)
            income = int(np.clip(rng.lognormal(mean=np.log(58_000), sigma=0.28), 18_000, 120_000))
            housing = str(_weighted_choice(rng, ["Kutcha", "Semi-Pucca", "Houseless"], [0.62, 0.28, 0.10], 1)[0])
            disability = str(_weighted_choice(rng, config.DISABILITY_STATUSES, [0.89, 0.05, 0.02, 0.02, 0.02], 1)[0])
            social = str(_weighted_choice(rng, config.SOCIAL_CATEGORIES, [0.10, 0.34, 0.34, 0.18, 0.04], 1)[0])
            exp_ratio = rng.uniform(0.76, 0.96)

        elif arch == "urban_informal_worker":
            age = int(np.clip(rng.normal(35, 9.5), 19, 60))
            residence = "Urban"
            occupation = str(_weighted_choice(
                rng,
                ["Street Vendor / Small Trader", "Daily Wage Laborer", "Artisan / Craftsperson", "Domestic / Service Worker"],
                [0.32, 0.28, 0.20, 0.20], 1
            )[0])
            employment = "Self-Employed" if occupation in ("Street Vendor / Small Trader", "Artisan / Craftsperson") else "Daily Wage"
            education = str(_weighted_choice(
                rng, config.EDUCATION_LEVELS, [0.12, 0.26, 0.35, 0.19, 0.07, 0.01], 1
            )[0])
            family_size = int(np.clip(rng.poisson(3.2) + 1, 1, 7))
            land = 0.0
            income = int(np.clip(rng.lognormal(mean=np.log(130_000), sigma=0.28), 50_000, 275_000))
            housing = str(_weighted_choice(rng, ["Rented", "Semi-Pucca", "Kutcha", "Pucca"], [0.52, 0.26, 0.12, 0.10], 1)[0])
            disability = str(_weighted_choice(rng, config.DISABILITY_STATUSES, [0.95, 0.02, 0.01, 0.01, 0.01], 1)[0])
            social = str(_weighted_choice(rng, config.SOCIAL_CATEGORIES, [0.22, 0.40, 0.24, 0.07, 0.07], 1)[0])
            exp_ratio = rng.uniform(0.72, 0.93)

        elif arch == "middle_income_employed":
            age = int(np.clip(rng.normal(39, 8.5), 23, 60))
            residence = str(_weighted_choice(rng, ["Urban", "Rural"], [0.78, 0.22], 1)[0])
            occupation = str(_weighted_choice(
                rng, ["Salaried (Private)", "Government Employee", "Business Owner"], [0.55, 0.25, 0.20], 1
            )[0])
            if occupation == "Government Employee":
                employment = "Government Regular"
            elif occupation == "Salaried (Private)":
                employment = "Salaried"
            else:
                employment = "Self-Employed"
            education = str(_weighted_choice(
                rng, config.EDUCATION_LEVELS, [0.00, 0.02, 0.10, 0.22, 0.44, 0.22], 1
            )[0])
            family_size = int(np.clip(rng.poisson(2.7) + 1, 1, 6))
            land = round(float(rng.choice([0.0, 0.0, 0.0, rng.uniform(0.2, 2.0)])), 2)
            income = int(np.clip(rng.lognormal(mean=np.log(520_000), sigma=0.35), 260_000, 1_600_000))
            housing = str(_weighted_choice(rng, ["Pucca", "Rented"], [0.76, 0.24], 1)[0])
            disability = str(_weighted_choice(rng, config.DISABILITY_STATUSES, [0.97, 0.01, 0.01, 0.01, 0.00], 1)[0])
            social = str(_weighted_choice(rng, config.SOCIAL_CATEGORIES, [0.42, 0.32, 0.12, 0.04, 0.10], 1)[0])
            exp_ratio = rng.uniform(0.48, 0.72)

        elif arch == "elderly_vulnerable":
            age = int(np.clip(rng.normal(69, 6.5), 60, 90))
            residence = str(_weighted_choice(rng, ["Rural", "Urban"], [0.75, 0.25], 1)[0])
            occupation = str(_weighted_choice(rng, ["Retired / Homemaker", "Unemployed", "Farmer"], [0.58, 0.32, 0.10], 1)[0])
            if occupation == "Farmer":
                employment = "Self-Employed"
                land = round(float(rng.uniform(0.2, 1.0)), 2)
            elif occupation == "Unemployed":
                employment = "Unemployed"
                land = 0.0
            else:
                employment = "Retired / Not in Workforce"
                land = round(float(rng.choice([0.0, 0.0, 0.0, rng.uniform(0.1, 0.4)])), 2)
            education = str(_weighted_choice(
                rng, config.EDUCATION_LEVELS, [0.46, 0.28, 0.16, 0.06, 0.03, 0.01], 1
            )[0])
            family_size = int(np.clip(rng.poisson(1.5) + 1, 1, 4))
            income = int(np.clip(rng.lognormal(mean=np.log(44_000), sigma=0.30), 14_000, 95_000))
            housing = str(_weighted_choice(rng, ["Kutcha", "Semi-Pucca", "Pucca", "Houseless"], [0.42, 0.34, 0.16, 0.08], 1)[0])
            disability = str(_weighted_choice(rng, config.DISABILITY_STATUSES, [0.58, 0.18, 0.10, 0.07, 0.07], 1)[0])
            social = str(_weighted_choice(rng, config.SOCIAL_CATEGORIES, [0.20, 0.36, 0.26, 0.12, 0.06], 1)[0])
            exp_ratio = rng.uniform(0.78, 0.96)

        else:  # youth_unemployed
            age = int(np.clip(rng.normal(23, 2.8), 18, 30))
            residence = str(_weighted_choice(rng, ["Rural", "Urban"], [0.58, 0.42], 1)[0])
            occupation = str(_weighted_choice(rng, ["Unemployed", "Student / Apprentice"], [0.62, 0.38], 1)[0])
            employment = "Unemployed"
            education = str(_weighted_choice(
                rng, config.EDUCATION_LEVELS, [0.02, 0.06, 0.24, 0.36, 0.26, 0.06], 1
            )[0])
            family_size = int(np.clip(rng.poisson(3.6) + 1, 1, 7))
            land = 0.0
            income = int(np.clip(rng.lognormal(mean=np.log(48_000), sigma=0.35), 12_000, 125_000))
            housing = str(_weighted_choice(rng, ["Semi-Pucca", "Pucca", "Rented", "Kutcha"], [0.35, 0.25, 0.22, 0.18], 1)[0])
            disability = str(_weighted_choice(rng, config.DISABILITY_STATUSES, [0.92, 0.04, 0.02, 0.01, 0.01], 1)[0])
            social = str(_weighted_choice(rng, config.SOCIAL_CATEGORIES, [0.24, 0.38, 0.22, 0.10, 0.06], 1)[0])
            exp_ratio = rng.uniform(0.70, 0.92)

        # Monthly expenditure driven by income, family size, and urban/rural cost of living
        urban_adj = rng.uniform(1.06, 1.18) if residence == "Urban" else 1.0
        base_monthly_exp = (income / 12.0) * exp_ratio * urban_adj + family_size * rng.uniform(250, 550)
        monthly_exp = int(np.clip(base_monthly_exp, 1_200, min(income / 10.2 + 7_500, config.MAX_EXPENDITURE)))

        rows.append(
            {
                "Applicant_ID": applicant_id,
                "Age": age,
                "Gender": gender,
                "Annual_Income": income,
                "Occupation": occupation,
                "Education": education,
                "Family_Size": family_size,
                "State": state,
                "District": district,
                "Residence_Type": residence,
                "Disability_Status": disability,
                "Land_Ownership": land,
                "Housing_Type": housing,
                "Employment_Status": employment,
                "Monthly_Expenditure": monthly_exp,
                "Social_Category": social,
            }
        )

    df = pd.DataFrame(rows, columns=config.DATASET_COLUMNS)

    # Controlled missingness (~2%) for preprocessing demonstration
    missing_specs = {
        "Annual_Income": 0.025,
        "Education": 0.025,
        "Monthly_Expenditure": 0.020,
        "Land_Ownership": 0.020,
        "Housing_Type": 0.015,
    }
    for col, frac in missing_specs.items():
        mask = rng.random(n_records) < frac
        df.loc[mask, col] = np.nan

    if save:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.DATA_PATH, index=False)
        _write_dataset_readme(df)

    return df


def _write_dataset_readme(df: pd.DataFrame) -> None:
    """Write documentation explaining dataset fields and synthetic generation methodology."""
    readme_text = f"""# SchemeMatch Synthetic Beneficiary Dataset (`schemematch_beneficiaries.csv`)

> **IMPORTANT DISCLAIMER**: This dataset is **100% SYNTHETIC** and generated solely for the **SIH26192 (Smart India Hackathon)** prototype demonstration. No record represents an actual citizen or government welfare beneficiary.

## Overview
- **Total Records**: {len(df):,}
- **ID Format**: `SYN-SM-00001` to `SYN-SM-{len(df):05d}` (guaranteed unique)
- **Purpose**: Demonstrate unsupervised socio-economic clustering and rule-based government scheme eligibility screening.

## Column Specifications

| # | Column | Type | Description / Range |
|---|--------|------|---------------------|
| 1 | `Applicant_ID` | String | Unique synthetic identifier (`SYN-SM-XXXXX`) |
| 2 | `Age` | Integer | Applicant age in years (18–90) |
| 3 | `Gender` | Categorical | `Male`, `Female`, `Other` |
| 4 | `Annual_Income` | Float | Annual household income in INR (~2.5% controlled missing) |
| 5 | `Occupation` | Categorical | Primary occupation (12 categories) |
| 6 | `Education` | Categorical | Highest education level (~2.5% controlled missing) |
| 7 | `Family_Size` | Integer | Household members count (1–11) |
| 8 | `State` | Categorical | Indian state (12 major states) |
| 9 | `District` | Categorical | District mapped to the selected state |
| 10 | `Residence_Type` | Categorical | `Rural` or `Urban` |
| 11 | `Disability_Status` | Categorical | `No Disability`, `Physical`, `Visual`, `Hearing`, `Multiple / Severe` |
| 12 | `Land_Ownership` | Float | Agricultural land in acres (~2.0% controlled missing) |
| 13 | `Housing_Type` | Categorical | `Kutcha`, `Semi-Pucca`, `Pucca`, `Rented`, `Houseless` (~1.5% missing) |
| 14 | `Employment_Status` | Categorical | `Self-Employed`, `Daily Wage`, `Salaried`, `Government Regular`, `Unemployed`, `Retired / Not in Workforce` |
| 15 | `Monthly_Expenditure` | Float | Estimated monthly household spend in INR (~2.0% missing) |
| 16 | `Social_Category` | Categorical | `General`, `OBC`, `SC`, `ST`, `EWS` |

## Generation Methodology
Records are sampled from **six correlated socio-economic archetypes** rather than independent uniform distributions:
1. **Rural Agricultural Smallholders** (24%): Farmers/agricultural laborers with 0.25–6.5 acres land, larger families, and log-normal income scaled by landholding.
2. **Low-Income Rural Wage Households** (22%): Landless/marginal rural daily-wage workers with high Kutcha/Houseless housing prevalence.
3. **Urban Informal Workers** (18%): Urban street vendors, artisans, and service workers in rented or semi-pucca housing.
4. **Middle-Income Employed Households** (16%): Salaried, government, and business households with higher education and Pucca housing.
5. **Elderly & Vulnerable Dependents** (10%): Older citizens (60–90) with higher disability prevalence and low subsistence income.
6. **Young Unemployed / Apprentices** (10%): Youth aged 18–30 seeking employment.

Occupation is strictly coupled with `Employment_Status`, `Farmer` occupation with `Land_Ownership`, and `Monthly_Expenditure` with income, family size, and urban cost-of-living adjustments.
"""
    config.DATASET_README_PATH.write_text(readme_text, encoding="utf-8")


if __name__ == "__main__":
    generated = generate_synthetic_dataset(save=True)
    print(f"Generated {len(generated)} synthetic records at {config.DATA_PATH}")
    print("Missing values per column:")
    print(generated.isna().sum()[generated.isna().sum() > 0])
