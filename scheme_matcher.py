"""Rule-based Government Scheme Eligibility Engine for SchemeMatch.

IMPORTANT:
- Clustering NEVER determines legal eligibility.
- Rules are derived from official portals (pmkisan.gov.in, pmayg.nic.in,
  jansuraksha.gov.in, myscheme.gov.in).
- Where dataset fields cannot capture all statutory checks (e.g., Aadhaar KYC,
  Income Tax filings, BPL card, KCC limit), illustrative proxy thresholds or
  'Needs additional verification' statuses are explicitly shown.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

STATUS_ELIGIBLE = "Potentially eligible"
STATUS_NOT_ELIGIBLE = "Not eligible based on available information"
STATUS_VERIFY = "Needs additional verification"


SCHEMES_CATALOG: list[dict[str, Any]] = [
    {
        "scheme_id": "PM-KISAN",
        "name": "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)",
        "short_name": "PM-KISAN",
        "department": "Ministry of Agriculture & Farmers Welfare",
        "objective": "Provide ₹6,000/year income support in three equal installments to landholding farmer families.",
        "age_rule": "No specific age cap for adult landholding farmer family members (18+).",
        "income_rule": "No fixed income cap, but Income Tax payers and pensioners ≥ ₹10,000/month are excluded.",
        "household_rule": "Landholding farmer family (cultivable land > 0 acres).",
        "exclusions": (
            "Institutional landholders; Constitutional post holders; MPs/MLAs/Ministers/Mayors; "
            "Serving/retired Govt/PSU employees (except MTS/Class IV/Group D); Pensioners ≥ ₹10,000/mo; "
            "Income Tax payers; Registered professionals (Doctors, Engineers, Lawyers, CAs, Architects); NRIs."
        ),
        "illustrative_note": (
            "Illustrative proxy: Annual Income > ₹5,00,000 is flagged as potential Income Tax payer "
            "requiring verification; Govt employment is checked via Employment_Status."
        ),
        "official_url": "https://pmkisan.gov.in/",
        "myscheme_url": "https://www.myscheme.gov.in/schemes/pm-kisan",
    },
    {
        "scheme_id": "PMAY-G",
        "name": "Pradhan Mantri Awaas Yojana - Gramin (PMAY-G)",
        "short_name": "PMAY-G",
        "department": "Ministry of Rural Development",
        "objective": "Provide financial assistance for construction of a pucca house with basic amenities to houseless and kutcha-house rural households.",
        "age_rule": "Adult head of household (18+).",
        "income_rule": "Excluded if any household member earns > ₹15,000/month (₹1,80,000/year).",
        "household_rule": "Rural household that is Houseless or living in a Kutcha / 0-2 room dilapidated house.",
        "exclusions": (
            "Pucca house owners; Urban residents (covered under PMAY-U); Households with member earning > ₹15,000/mo; "
            "Govt employees; Income/Professional tax payers; Motorized 3/4-wheeler or mechanized agri equipment owners; "
            "KCC limit ≥ ₹50,000; ≥ 2.5 acres irrigated or ≥ 5 acres unirrigated land."
        ),
        "illustrative_note": (
            "Illustrative proxy: Semi-Pucca housing is flagged for Awaas+/SECC room-count verification; "
            "Land ≥ 2.5 acres triggers irrigated/unirrigated verification."
        ),
        "official_url": "https://pmayg.nic.in/",
        "myscheme_url": "https://www.myscheme.gov.in/schemes/pmay-g",
    },
    {
        "scheme_id": "PMJJBY",
        "name": "Pradhan Mantri Jeevan Jyoti Bima Yojana (PMJJBY)",
        "short_name": "PMJJBY",
        "department": "Department of Financial Services, Ministry of Finance",
        "objective": "One-year renewable life insurance cover of ₹2,00,000 for death due to any reason (₹436/year premium).",
        "age_rule": "18 to 50 years (cover continues up to age 55 upon renewal).",
        "income_rule": "No income restriction.",
        "household_rule": "Individual savings bank or post office account with Aadhaar KYC and auto-debit consent.",
        "exclusions": "Age < 18 or > 50 years at entry; Enrollment through more than one bank/post office account.",
        "illustrative_note": (
            "Bank account ownership, Aadhaar KYC, and auto-debit consent are not captured in the dataset "
            "and must be verified at enrollment."
        ),
        "official_url": "https://jansuraksha.gov.in/",
        "myscheme_url": "https://www.myscheme.gov.in/schemes/pmjjby",
    },
    {
        "scheme_id": "PMSBY",
        "name": "Pradhan Mantri Suraksha Bima Yojana (PMSBY)",
        "short_name": "PMSBY",
        "department": "Department of Financial Services, Ministry of Finance",
        "objective": "One-year accidental death & disability insurance cover up to ₹2,00,000 (₹20/year premium).",
        "age_rule": "18 to 70 years.",
        "income_rule": "No income restriction.",
        "household_rule": "Individual savings bank or post office account with Aadhaar KYC and auto-debit consent.",
        "exclusions": "Age < 18 or > 70 years; Multiple account enrollments.",
        "illustrative_note": (
            "Bank account ownership, Aadhaar KYC, and auto-debit consent are not captured in the dataset "
            "and must be verified at enrollment."
        ),
        "official_url": "https://jansuraksha.gov.in/",
        "myscheme_url": "https://www.myscheme.gov.in/schemes/pmsby",
    },
    {
        "scheme_id": "NSAP",
        "name": "National Social Assistance Programme (NSAP)",
        "short_name": "NSAP",
        "department": "Ministry of Rural Development",
        "objective": "Social pension & assistance for BPL elderly (IGNOAPS: 60+), widows (IGNWPS: 40–79), and persons with severe disabilities (IGNDPS: 18+).",
        "age_rule": "IGNOAPS: ≥ 60 yrs | IGNWPS (Widow): 40–79 yrs | IGNDPS (Disability): ≥ 18 yrs.",
        "income_rule": "Applicant must belong to a Below Poverty Line (BPL) / destitute household.",
        "household_rule": "BPL household; elderly (60+), severe/multiple disability (18+), or widow (40–79).",
        "exclusions": "Non-BPL households; Regular salaried/government employment.",
        "illustrative_note": (
            "Illustrative proxy: Annual Income ≤ ₹1,00,000 is used as a BPL screening indicator; "
            "marital/widow status and official BPL card / disability certificate require verification."
        ),
        "official_url": "https://nsap.nic.in/",
        "myscheme_url": "https://www.myscheme.gov.in/schemes/nsap",
    },
]

SCHEME_BY_ID = {s["scheme_id"]: s for s in SCHEMES_CATALOG}


def _is_missing(val: Any) -> bool:
    return val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val)


def evaluate_pm_kisan(applicant: dict[str, Any]) -> dict[str, Any]:
    matched, unmatched, missing = [], [], []
    occ = applicant.get("Occupation")
    emp = applicant.get("Employment_Status")
    land = applicant.get("Land_Ownership")
    income = applicant.get("Annual_Income")

    if _is_missing(land):
        missing.append("Land Ownership (acres) is missing — required to confirm landholding farmer status.")
    elif float(land) <= 0:
        unmatched.append("No agricultural land owned (Land Ownership = 0 acres); PM-KISAN requires cultivable landholding.")
    else:
        matched.append(f"Owns {float(land):.2f} acres of agricultural land.")

    if occ in ("Farmer", "Agricultural Laborer"):
        matched.append(f"Occupation is '{occ}'.")
    elif not _is_missing(occ):
        if _is_missing(land) or float(land) <= 0:
            unmatched.append(f"Primary occupation is '{occ}' without landholding.")
        else:
            missing.append(f"Occupation is '{occ}'; verify if family cultivates the owned land.")

    if emp == "Government Regular" or occ == "Government Employee":
        unmatched.append("Government regular employees are excluded (except MTS/Class IV/Group D).")

    if not _is_missing(income):
        if float(income) > 500_000:
            missing.append(
                f"Annual income (₹{float(income):,.0f}) may fall in Income Tax bracket — verify tax-payer exclusion."
            )
        else:
            matched.append(f"Annual income (₹{float(income):,.0f}) is below illustrative tax-exclusion threshold.")
    else:
        missing.append("Annual Income is missing — verify Income Tax payer exclusion.")

    missing.append("Verify non-exclusion: constitutional posts, registered professionals, NRI status, and e-KYC.")

    if unmatched:
        status = STATUS_NOT_ELIGIBLE
        explanation = "Excluded or lacks required landholding farmer criteria."
    elif _is_missing(land) or (not _is_missing(income) and float(income) > 500_000):
        status = STATUS_VERIFY
        explanation = "Requires verification of land records or Income Tax exclusion."
    else:
        status = STATUS_ELIGIBLE
        explanation = "Meets landholding farmer criteria with no observed exclusions; complete official e-KYC."

    return {
        **SCHEME_BY_ID["PM-KISAN"],
        "status": status,
        "matched_conditions": matched,
        "unmatched_conditions": unmatched,
        "missing_info": missing,
        "explanation": explanation,
    }


def evaluate_pmay_g(applicant: dict[str, Any]) -> dict[str, Any]:
    matched, unmatched, missing = [], [], []
    res = applicant.get("Residence_Type")
    housing = applicant.get("Housing_Type")
    income = applicant.get("Annual_Income")
    emp = applicant.get("Employment_Status")
    occ = applicant.get("Occupation")
    land = applicant.get("Land_Ownership")

    if res == "Rural":
        matched.append("Rural household (Residence Type = Rural).")
    elif not _is_missing(res):
        unmatched.append(f"Residence Type is '{res}'; PMAY-G is strictly for Rural households (see PMAY-U for Urban).")
    else:
        missing.append("Residence Type is missing.")

    if _is_missing(housing):
        missing.append("Housing Type is missing — required to verify Kutcha/Houseless deprivation.")
    elif housing in ("Kutcha", "Houseless"):
        matched.append(f"Housing deprivation met (Housing Type = '{housing}').")
    elif housing == "Semi-Pucca":
        missing.append("Housing Type is 'Semi-Pucca' — verify if ≤ 2 rooms with kutcha walls/roof under Awaas+.")
    else:
        unmatched.append(f"Housing Type is '{housing}'; Pucca/Rented households are generally excluded from PMAY-G.")

    if emp == "Government Regular" or occ == "Government Employee":
        unmatched.append("Government regular employees are excluded under PMAY-G automatic exclusion criteria.")

    if _is_missing(income):
        missing.append("Annual Income is missing — verify household monthly income ≤ ₹15,000 (₹1,80,000/yr).")
    elif float(income) > 180_000:
        unmatched.append(
            f"Annual income ₹{float(income):,.0f} exceeds PMAY-G 2.0 threshold of ₹1,80,000/yr (₹15,000/mo)."
        )
    else:
        matched.append(f"Annual income ₹{float(income):,.0f} is within the ₹1,80,000/yr threshold.")

    if not _is_missing(land):
        if float(land) >= 5.0:
            unmatched.append(f"Land Ownership ({float(land):.2f} acres) ≥ 5.0 acres (unirrigated exclusion limit).")
        elif float(land) >= 2.5:
            missing.append(
                f"Land Ownership is {float(land):.2f} acres — excluded if ≥ 2.5 acres is irrigated land."
            )
        else:
            matched.append(f"Land Ownership ({float(land):.2f} acres) is below 2.5-acre exclusion limit.")

    missing.append("Verify non-ownership of motorized 3/4-wheeler, mechanized agri equipment, KCC ≥ ₹50k, and tax status.")

    if unmatched:
        status = STATUS_NOT_ELIGIBLE
        explanation = "Does not meet rural housing deprivation or hits PMAY-G exclusion criteria."
    elif _is_missing(housing) or _is_missing(income) or housing == "Semi-Pucca" or (not _is_missing(land) and float(land) >= 2.5):
        status = STATUS_VERIFY
        explanation = "Meets baseline rural check, but housing/land/income details require Awaas+ verification."
    else:
        status = STATUS_ELIGIBLE
        explanation = "Meets rural housing deprivation and income criteria; subject to Gram Sabha / Awaas+ verification."

    return {
        **SCHEME_BY_ID["PMAY-G"],
        "status": status,
        "matched_conditions": matched,
        "unmatched_conditions": unmatched,
        "missing_info": missing,
        "explanation": explanation,
    }


def _evaluate_jan_suraksha_insurance(
    applicant: dict[str, Any],
    scheme_id: str,
    min_age: int,
    max_age: int,
) -> dict[str, Any]:
    matched, unmatched, missing = [], [], []
    age = applicant.get("Age")

    if _is_missing(age):
        missing.append(f"Age is missing — must be between {min_age} and {max_age} years.")
    else:
        age_val = int(age)
        if min_age <= age_val <= max_age:
            matched.append(f"Age ({age_val} yrs) is within eligible range ({min_age}–{max_age} yrs).")
        else:
            unmatched.append(f"Age ({age_val} yrs) is outside eligible range ({min_age}–{max_age} yrs).")

    missing.append("Verify active individual savings bank/post office account with Aadhaar KYC and auto-debit consent.")

    if unmatched:
        status = STATUS_NOT_ELIGIBLE
        explanation = f"Applicant age is outside the {min_age}–{max_age} years eligibility window."
    elif _is_missing(age):
        status = STATUS_VERIFY
        explanation = "Age information is required to confirm eligibility."
    else:
        status = STATUS_ELIGIBLE
        explanation = f"Meets {min_age}–{max_age} age requirement; enroll via Aadhaar-linked bank/post office account."

    return {
        **SCHEME_BY_ID[scheme_id],
        "status": status,
        "matched_conditions": matched,
        "unmatched_conditions": unmatched,
        "missing_info": missing,
        "explanation": explanation,
    }


def evaluate_nsap(applicant: dict[str, Any]) -> dict[str, Any]:
    matched, unmatched, missing = [], [], []
    age = applicant.get("Age")
    income = applicant.get("Annual_Income")
    disability = applicant.get("Disability_Status")
    emp = applicant.get("Employment_Status")
    gender = applicant.get("Gender")

    if emp in ("Government Regular", "Salaried"):
        unmatched.append(f"Employment Status '{emp}' indicates regular formal income (non-destitute).")

    bpl_ok = None
    if _is_missing(income):
        missing.append("Annual Income is missing — BPL / destitution status cannot be screened.")
    elif float(income) <= 100_000:
        bpl_ok = True
        matched.append(f"Annual income (₹{float(income):,.0f}) falls within illustrative BPL screening proxy (≤ ₹1,00,000).")
    else:
        bpl_ok = False
        unmatched.append(f"Annual income (₹{float(income):,.0f}) exceeds illustrative BPL screening proxy (> ₹1,00,000).")

    subscheme_match = False
    age_val = int(age) if not _is_missing(age) else None

    if age_val is not None and age_val >= 60:
        matched.append(f"Age ({age_val} yrs) qualifies for IGNOAPS (Old Age Pension, ≥ 60 yrs).")
        subscheme_match = True
    if disability in ("Multiple / Severe", "Physical", "Visual", "Hearing") and (age_val is None or age_val >= 18):
        if disability == "Multiple / Severe":
            matched.append("Severe/Multiple disability qualifies for IGNDPS (Disability Pension, ≥ 18 yrs).")
            subscheme_match = True
        else:
            missing.append(
                f"Disability Status is '{disability}' — IGNDPS requires ≥ 80% / severe or multiple disability certificate."
            )
    if gender == "Female" and age_val is not None and 40 <= age_val <= 79:
        missing.append("Female aged 40–79: verify marital/widow status for IGNWPS (Widow Pension).")

    if not subscheme_match and not unmatched and not any("IGNDPS" in m or "IGNWPS" in m for m in missing):
        unmatched.append("Does not meet age (≥ 60) or severe disability criteria for IGNOAPS/IGNDPS (unless eligible widow under IGNWPS).")

    missing.append("Official BPL Ration Card / State BPL list verification required.")

    if unmatched:
        status = STATUS_NOT_ELIGIBLE
        explanation = "Does not meet NSAP BPL or demographic sub-scheme criteria based on available data."
    elif subscheme_match and bpl_ok:
        status = STATUS_ELIGIBLE
        explanation = "Matches demographic & illustrative BPL criteria for NSAP sub-scheme; verify official BPL listing."
    else:
        status = STATUS_VERIFY
        explanation = "Requires verification of BPL status, disability percentage (≥80%), or widow status."

    return {
        **SCHEME_BY_ID["NSAP"],
        "status": status,
        "matched_conditions": matched,
        "unmatched_conditions": unmatched,
        "missing_info": missing,
        "explanation": explanation,
    }


def evaluate_applicant_all_schemes(applicant: dict[str, Any] | pd.Series) -> list[dict[str, Any]]:
    """Evaluate all 5 government schemes for a single applicant."""
    data = applicant.to_dict() if isinstance(applicant, pd.Series) else dict(applicant)
    return [
        evaluate_pm_kisan(data),
        evaluate_pmay_g(data),
        _evaluate_jan_suraksha_insurance(data, "PMJJBY", 18, 50),
        _evaluate_jan_suraksha_insurance(data, "PMSBY", 18, 70),
        evaluate_nsap(data),
    ]


def batch_evaluate_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate all schemes across the dataset and return per-applicant flags & scheme summary."""
    scheme_ids = [s["scheme_id"] for s in SCHEMES_CATALOG]
    records = []
    any_eligible_count = 0

    for _, row in df.iterrows():
        results = evaluate_applicant_all_schemes(row)
        rec = {"Applicant_ID": row["Applicant_ID"]}
        eligible_here = False
        for res in results:
            rec[res["scheme_id"]] = res["status"]
            if res["status"] == STATUS_ELIGIBLE:
                eligible_here = True
        if eligible_here:
            any_eligible_count += 1
        records.append(rec)

    per_applicant_df = pd.DataFrame(records)

    summary_rows = []
    for sid in scheme_ids:
        vc = per_applicant_df[sid].value_counts()
        summary_rows.append(
            {
                "Scheme": sid,
                STATUS_ELIGIBLE: int(vc.get(STATUS_ELIGIBLE, 0)),
                STATUS_VERIFY: int(vc.get(STATUS_VERIFY, 0)),
                STATUS_NOT_ELIGIBLE: int(vc.get(STATUS_NOT_ELIGIBLE, 0)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.attrs["any_potentially_eligible_applicants"] = any_eligible_count
    return per_applicant_df, summary_df
