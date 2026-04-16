"""Central configuration for the Banking Next Best Offer Two Tower MVP."""

import os
from pathlib import Path

# ── Project paths ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_MODELS = PROJECT_ROOT / "data" / "models"

# ── Synthetic data settings ──────────────────────────────────────────────────
N_CUSTOMERS = 10_000
N_NEGATIVE_RATIO = 4          # negatives per positive interaction
RANDOM_SEED = 42

# ── Product categories ───────────────────────────────────────────────────────
PRODUCT_CATEGORIES = [
    "CreditCard",
    "HouseCredit",
    "CarLoan",
    "PersonalLoan",
    "Savings",
    "Insurance",
    "Investment",
    "Payroll",
]

# ── Feature engineering ──────────────────────────────────────────────────────
CUSTOMER_NUMERICAL_COLS = [
    "age", "monthly_income", "monthly_expenses", "avg_monthly_balance",
    "total_savings", "number_of_transactions_monthly", "avg_transaction_amount",
    "credit_score", "debt_to_income_ratio", "tenure_months",
    "digital_channel_frequency", "num_products_held",
]

CUSTOMER_CATEGORICAL_COLS = [
    "gender", "marital_status", "education_level",
    "occupation_category", "region",
]

CUSTOMER_BOOLEAN_COLS = ["uses_mobile_app", "uses_online_banking"]

PRODUCT_NUMERICAL_COLS = [
    "interest_rate_annual", "min_amount", "max_amount", "max_term_months",
    "min_income_required", "min_credit_score", "annual_fee",
    "target_age_min", "target_age_max", "commission_value",
]

PRODUCT_CATEGORICAL_COLS = [
    "product_category", "product_subcategory", "risk_level", "reward_type",
]

PRODUCT_BOOLEAN_COLS = ["has_insurance_included", "is_digital_only"]

# ── Model architecture ───────────────────────────────────────────────────────
EMBEDDING_DIM = 32            # final embedding dimension for both towers

CUSTOMER_TOWER_LAYERS = [128, 64]   # hidden layers before embedding layer
PRODUCT_TOWER_LAYERS = [64, 32]     # hidden layers before embedding layer

DROPOUT_RATE = 0.3
USE_BATCH_NORM = True

# ── Training hyperparameters ─────────────────────────────────────────────────
LEARNING_RATE = 1e-3
BATCH_SIZE = 256
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5
REDUCE_LR_FACTOR = 0.5

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ── Retrieval ────────────────────────────────────────────────────────────────
ANNOY_N_TREES = 100
ANNOY_METRIC = "dot"
TOP_K_DEFAULT = 5
