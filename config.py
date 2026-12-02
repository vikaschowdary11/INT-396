"""Central configuration, feature schemas, domain constants, and theme settings for SchemeMatch."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_PATH = DATA_DIR / "schemematch_beneficiaries.csv"
DATASET_README_PATH = DATA_DIR / "DATASET_README.md"

KMEANS_MODEL_PATH = MODEL_DIR / "kmeans_model.pkl"
PIPELINE_PATH = MODEL_DIR / "preprocessing_pipeline.pkl"
MODEL_ARTIFACTS_PATH = MODEL_DIR / "model_artifacts.joblib"

# Raw numeric & categorical columns in the dataset
NUMERICAL_FEATURES = [
    "Age",
    "Annual_Income",
    "Family_Size",
    "Monthly_Expenditure",
    "Land_Ownership",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "Education",
    "State",
    "Residence_Type",
    "Disability_Status",
    "Housing_Type",
    "Employment_Status",
    "Social_Category",
]

# Sensitive / geographic attributes excluded from core socio-economic clustering
# (used instead for eligibility rules and post-hoc fairness/demographic auditing)
SENSITIVE_AND_GEO_EXCLUDED = [
    "Gender",
    "Social_Category",
    "Disability_Status",
    "State",
    "District",
]

# Engineered core socio-economic features for optimized clustering
CORE_NUMERICAL_FEATURES = [
    "Age",
    "Log_Annual_Income",
    "Log_Per_Capita_Income",
    "Family_Size",
    "Expenditure_Income_Ratio",
    "Log_Land_Ownership",
]

CORE_CATEGORICAL_FEATURES = [
    "Residence_Type",
    "Housing_Type",
    "Employment_Status",
    "Education",
]

ALL_INPUT_FEATURES = [
    "Age",
    "Gender",
    "Annual_Income",
    "Occupation",
    "Education",
    "Family_Size",
    "State",
    "District",
    "Residence_Type",
    "Disability_Status",
    "Land_Ownership",
    "Housing_Type",
    "Employment_Status",
    "Monthly_Expenditure",
    "Social_Category",
]

DATASET_COLUMNS = ["Applicant_ID"] + ALL_INPUT_FEATURES

# Valid domain values
GENDERS = ["Male", "Female", "Other"]

OCCUPATIONS = [
    "Farmer",
    "Agricultural Laborer",
    "Daily Wage Laborer",
    "Artisan / Craftsperson",
    "Street Vendor / Small Trader",
    "Domestic / Service Worker",
    "Salaried (Private)",
    "Government Employee",
    "Business Owner",
    "Unemployed",
    "Student / Apprentice",
    "Retired / Homemaker",
]

EDUCATION_LEVELS = [
    "No Formal Education",
    "Primary",
    "Secondary",
    "Higher Secondary",
    "Graduate",
    "Postgraduate",
]

RESIDENCE_TYPES = ["Rural", "Urban"]

# Use "No Disability" instead of "None" so CSV readers never coerce it to NaN
DISABILITY_STATUSES = [
    "No Disability",
    "Physical",
    "Visual",
    "Hearing",
    "Multiple / Severe",
]

HOUSING_TYPES = [
    "Kutcha",
    "Semi-Pucca",
    "Pucca",
    "Rented",
    "Houseless",
]

EMPLOYMENT_STATUSES = [
    "Self-Employed",
    "Daily Wage",
    "Salaried",
    "Government Regular",
    "Unemployed",
    "Retired / Not in Workforce",
]

SOCIAL_CATEGORIES = ["General", "OBC", "SC", "ST", "EWS"]

STATE_DISTRICTS = {
    "Uttar Pradesh": ["Lucknow", "Varanasi", "Prayagraj", "Kanpur", "Gorakhpur", "Agra"],
    "Maharashtra": ["Pune", "Nagpur", "Nashik", "Aurangabad", "Thane", "Kolhapur"],
    "Bihar": ["Patna", "Gaya", "Muzaffarpur", "Bhagalpur", "Darbhanga", "Purnia"],
    "West Bengal": ["Kolkata", "Howrah", "Darjeeling", "Murshidabad", "Bardhaman", "Malda"],
    "Madhya Pradesh": ["Bhopal", "Indore", "Jabalpur", "Gwalior", "Ujjain", "Sagar"],
    "Rajasthan": ["Jaipur", "Jodhpur", "Udaipur", "Kota", "Bikaner", "Ajmer"],
    "Tamil Nadu": ["Chennai", "Coimbatore", "Madurai", "Tiruchirappalli", "Salem", "Tirunelveli"],
    "Karnataka": ["Bengaluru", "Mysuru", "Hubballi", "Mangaluru", "Belagavi", "Kalaburagi"],
    "Gujarat": ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Bhavnagar", "Kutch"],
    "Odisha": ["Bhubaneswar", "Cuttack", "Puri", "Sambalpur", "Rourkela", "Koraput"],
    "Andhra Pradesh": ["Visakhapatnam", "Vijayawada", "Guntur", "Tirupati", "Kurnool", "Kakinada"],
    "Telangana": ["Hyderabad", "Warangal", "Nizamabad", "Karimnagar", "Khammam", "Nalgonda"],
}

STATES = list(STATE_DISTRICTS.keys())

# Validation bounds
MIN_AGE, MAX_AGE = 18, 95
MIN_INCOME, MAX_INCOME = 0, 5_000_000
MIN_FAMILY_SIZE, MAX_FAMILY_SIZE = 1, 15
MIN_EXPENDITURE, MAX_EXPENDITURE = 500, 400_000
MIN_LAND, MAX_LAND = 0.0, 50.0

# Random seed and clustering defaults
RANDOM_STATE = 42
N_SYNTHETIC_RECORDS = 5000
DEFAULT_N_CLUSTERS = 5
ELBOW_K_RANGE = list(range(2, 11))

# Dark Navy & Blue Government-Tech Theme
THEME = {
    "bg_primary": "#0A1628",
    "bg_secondary": "#112240",
    "bg_card": "#162A4A",
    "border": "#233B66",
    "accent_blue": "#3B82F6",
    "accent_cyan": "#06B6D4",
    "accent_emerald": "#10B981",
    "accent_amber": "#F59E0B",
    "accent_rose": "#EF4444",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "chart_palette": [
        "#3B82F6",
        "#06B6D4",
        "#10B981",
        "#F59E0B",
        "#A855F7",
        "#EC4899",
        "#6366F1",
        "#14B8A6",
    ],
}
