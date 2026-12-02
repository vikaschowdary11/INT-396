# SchemeMatch Synthetic Beneficiary Dataset (`schemematch_beneficiaries.csv`)

> **IMPORTANT DISCLAIMER**: This dataset is **100% SYNTHETIC** and generated solely for the **SIH26192 (Smart India Hackathon)** prototype demonstration. No record represents an actual citizen or government welfare beneficiary.

## Overview
- **Total Records**: 5,000
- **ID Format**: `SYN-SM-00001` to `SYN-SM-05000` (guaranteed unique)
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
