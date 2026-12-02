# SchemeMatch — Beneficiary Clustering for Government Scheme Matching (SIH26192)

An end-to-end Machine Learning and GovTech prototype built for **Smart India Hackathon (SIH26192)** that separates **unsupervised socio-economic beneficiary segmentation** from an **independent, deterministic rule-based eligibility engine** for Indian public welfare schemes.

> **Synthetic Data & Legal Disclaimer:** All 5,000 baseline records in `data/schemematch_beneficiaries.csv` are **100% synthetic** (`SYN-SM-00001` to `SYN-SM-05000`) and do not represent real citizens. Unsupervised clustering is used strictly for socio-economic profiling and macro outreach—it **never** grants or denies legal eligibility. Final eligibility must always be verified on official government portals.

---

## Problem Statement

Citizens—especially in rural and informal-sector households—often miss overlapping welfare entitlements across central and state schemes due to fragmented rules, documentation barriers, and limited awareness. Conversely, using opaque ML classifiers to decide legal benefit eligibility raises fairness and accountability risks.

**SchemeMatch** solves this with a strict separation of concerns:
1. **Unsupervised Socio-Economic Clustering** (`K-Means`, $k=5$) segments households by core livelihood, housing, income, and landholding patterns—**excluding** sensitive and geographic attributes (`Gender`, `Social_Category`, `Disability_Status`, `State`, `District`) from distance calculations.
2. **Rule-Based Statutory Screening** independently evaluates each applicant against official eligibility rules and exclusions for five major Indian welfare schemes.

---

## Key Features

### 9-Page Interactive Streamlit Dashboard (`app.py`)
- **Dashboard Overview**: Population KPIs, state/occupation/income distributions, and cluster segment breakdown.
- **Beneficiary Explorer**: Filterable 5,000-record table with demographic & cluster inspection and CSV export.
- **Add New Applicant**: Real-time inference for new applicants using the saved preprocessing pipeline and K-Means model (without retraining), paired with instant scheme screening.
- **ML Clustering**: Interactive 2D PCA cluster projection and feature distribution inspection.
- **Cluster Analysis**: Segment profiles and post-hoc demographic fairness auditing across sensitive attributes.
- **Scheme Recommendations**: Cluster-level scheme coverage and macro outreach insights.
- **Eligibility Checker**: Per-applicant rule-by-rule breakdown with `Potentially eligible`, `Needs additional verification`, and `Not eligible based on available information` statuses plus official portal links.
- **Model Evaluation**: Elbow curve, Silhouette/DB/CH comparisons, ablation study (`StandardScaler`, `RobustScaler`, PCA, DBSCAN, K-Prototypes), and 10-seed ARI stability results.
- **About the Project**: Architecture summary, limitations, and official portal references.

### Covered Government Schemes (`scheme_matcher.py`)
| Scheme | Ministry / Department | Primary Focus | Official Portal |
|---|---|---|---|
| **PM-KISAN** | Ministry of Agriculture & Farmers Welfare | ₹6,000/yr support for landholding farmer families | [pmkisan.gov.in](https://pmkisan.gov.in/) |
| **PMAY-G** | Ministry of Rural Development | Rural housing assistance for houseless / kutcha households | [pmayg.nic.in](https://pmayg.nic.in/) |
| **PMJJBY** | Dept. of Financial Services | Life insurance cover (ages 18–50) | [jansuraksha.gov.in](https://jansuraksha.gov.in/) |
| **PMSBY** | Dept. of Financial Services | Accidental death & disability cover (ages 18–70) | [jansuraksha.gov.in](https://jansuraksha.gov.in/) |
| **NSAP** | Ministry of Rural Development | Social assistance pensions (Old Age / Disability) | [nsap.nic.in](https://nsap.nic.in/) |

---

## ML Methodology & Experimental Results

- **Feature Engineering (`preprocessing.py`)**: Drops collinear raw `Monthly_Expenditure` ($r = 0.976$ with `Annual_Income`) and sensitive/geographic columns; derives `Log_Annual_Income`, `Log_Per_Capita_Income`, `Expenditure_Income_Ratio`, and `Log_Land_Ownership`; balances categorical one-hot blocks (`weight = 0.55`), compressing the feature space from **61** to **25** dimensions.
- **Production Model (`clustering.py`, `model.py`)**: `K-Means` ($k=5$, `k-means++`, `StandardScaler + log1p(PCI, Land)`).

| Model / Experiment (`k=5`, `w=0.55` where weighted) | Dims | Silhouette | Davies-Bouldin | Calinski-Harabasz | 80% Subsample ARI | 50/50 Disjoint ARI |
|---|---:|---:|---:|---:|---:|---:|
| Baseline K-Means (All 61 OHE dims, StandardScaler) | 61 | 0.1490 | 2.0394 | 765.92 | — | — |
| Prior StandardScaler (raw PCI, raw Land) | 25 | 0.2437 | 1.3052 | 1554.89 | 0.9851 ± 0.0068 | 0.9022 ± 0.0257 |
| RobustScaler (raw PCI, raw Land — collapsed 68.5%) | 25 | 0.5008 | 0.7216 | 4196.11 | — | — |
| RobustScaler + `log1p(PCI, Land)` | 25 | 0.2763 | 1.2354 | 2491.87 | 0.9787 ± 0.0090 | 0.9252 ± 0.0351 |
| **Frozen Production: `StandardScaler + log1p(PCI, Land)`** | **25** | **0.2719** | **1.2437** | **1860.46** | **0.9878 ± 0.0050** | **0.9351 ± 0.0390** |

**Discovered Beneficiary Archetypes ($K=5$):**
1. Urban Low-Income & Informal Workers
2. Low-Income Rural Households
3. Agricultural Households (99.4% rural)
4. Elderly & Vulnerable Dependents
5. Middle-Income Employed Households

---

## Project Structure

```text
├── .streamlit/
│   └── config.toml                 # Dark navy theme matching config.THEME
├── .vscode/
│   ├── launch.json                 # One-click F5 launch/debug in VS Code
│   └── settings.json               # Python interpreter settings
├── data/
│   ├── DATASET_README.md           # Synthetic dataset schema & methodology
│   └── schemematch_beneficiaries.csv
├── ieee_research_paper/            # IEEE conference paper (PDF, DOCX, LaTeX, figures, tables)
├── models/                         # Saved pipeline, K-Means model & evaluation artifacts
├── utils/
│   ├── helpers.py                  # Artifact loader (with auto-train fallback) & UI helpers
│   └── visualization.py            # Plotly dark-theme chart builders
├── app.py                          # 9-page Streamlit dashboard entry point
├── clustering.py                   # K-Means, ablations, DBSCAN, K-Prototypes & fairness profiling
├── config.py                       # Feature schemas, domain constants & dark navy theme palette
├── data_generator.py               # Correlated synthetic beneficiary dataset generator
├── model.py                        # End-to-end training & evaluation pipeline
├── preprocessing.py                # SocioEconomicFeatureEngineer & ColumnTransformer
├── requirements.txt                # Python dependencies
└── scheme_matcher.py               # Independent rule-based eligibility engine
```

---

## Local Setup & Running in VS Code

### Prerequisites
- Python **3.10+** (tested on Python 3.13)

### 1. Clone & Install Dependencies
```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

### 2. Run the Dashboard
```bash
streamlit run app.py
```
Then open `http://localhost:8501` in your browser.

> **VS Code:** Open the folder in VS Code and press **`F5`** using the included **Run SchemeMatch (Streamlit)** launch configuration.
>
> **Retraining (optional):** Run `python model.py` to regenerate `data/schemematch_beneficiaries.csv` and retrain `models/`.

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (public repository recommended for free tier).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **Create app** and select:
   - **Repository:** `<your-username>/<repo-name>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**.
   - Pre-trained artifacts in `models/` are included for fast startup, and `utils/helpers.py` also includes an automatic training fallback if artifacts are ever absent.

---

## Limitations & Official References

- Synthetic data cannot observe real Aadhaar e-KYC, Income Tax filings, official BPL Ration Cards, KCC credit limits, or SECC/Awaas+ survey records; those checks are flagged as **`Needs additional verification`** or clearly labeled illustrative proxies.
- Official scheme references: [myscheme.gov.in](https://www.myscheme.gov.in/), [pmkisan.gov.in](https://pmkisan.gov.in/), [pmayg.nic.in](https://pmayg.nic.in/), [jansuraksha.gov.in](https://jansuraksha.gov.in/), [nsap.nic.in](https://nsap.nic.in/).
