"""Data schemas and validation for the Banking Next Best Offer project."""

from dataclasses import dataclass, field
from typing import List, Optional

# ── Allowed categorical values ───────────────────────────────────────────────

GENDERS = ["M", "F", "Other"]
MARITAL_STATUSES = ["Single", "Married", "Divorced", "Widowed"]
EDUCATION_LEVELS = ["HighSchool", "Bachelor", "Master", "PhD", "Other"]
OCCUPATION_CATEGORIES = ["Salaried", "SelfEmployed", "Retired", "Student", "Unemployed"]
REGIONS = [
    "North", "South", "East", "West", "Central",
    "Northeast", "Southeast", "Northwest", "Southwest", "Metro",
]
PRODUCT_CATEGORIES = [
    "CreditCard", "HouseCredit", "CarLoan", "PersonalLoan",
    "Savings", "Insurance", "Investment", "Payroll",
]
PRODUCT_SUBCATEGORIES = [
    "Classic", "Gold", "Platinum", "Black", "Premium",
    "Basic", "Standard", "Plus", "Elite", "Starter",
    "Fixed", "Variable", "Flexible",
]
RISK_LEVELS = ["Low", "Medium", "High"]
REWARD_TYPES = ["Cashback", "Points", "Miles", "None"]
CHANNELS = ["Branch", "Mobile", "Web", "CallCenter", "Campaign"]


# ── Schema definitions ───────────────────────────────────────────────────────

@dataclass
class CustomerSchema:
    """Expected schema for the customers matrix."""
    columns = {
        "customer_id":                    {"dtype": "str",   "nullable": False},
        "age":                            {"dtype": "int",   "nullable": False, "min": 18, "max": 90},
        "gender":                         {"dtype": "cat",   "nullable": False, "values": GENDERS},
        "marital_status":                 {"dtype": "cat",   "nullable": False, "values": MARITAL_STATUSES},
        "education_level":                {"dtype": "cat",   "nullable": False, "values": EDUCATION_LEVELS},
        "occupation_category":            {"dtype": "cat",   "nullable": False, "values": OCCUPATION_CATEGORIES},
        "region":                         {"dtype": "cat",   "nullable": False, "values": REGIONS},
        "monthly_income":                 {"dtype": "float", "nullable": False, "min": 0},
        "monthly_expenses":               {"dtype": "float", "nullable": False, "min": 0},
        "avg_monthly_balance":            {"dtype": "float", "nullable": False, "min": 0},
        "total_savings":                  {"dtype": "float", "nullable": False, "min": 0},
        "number_of_transactions_monthly": {"dtype": "int",   "nullable": False, "min": 0},
        "avg_transaction_amount":         {"dtype": "float", "nullable": False, "min": 0},
        "credit_score":                   {"dtype": "int",   "nullable": False, "min": 300, "max": 850},
        "debt_to_income_ratio":           {"dtype": "float", "nullable": False, "min": 0, "max": 5.0},
        "tenure_months":                  {"dtype": "int",   "nullable": False, "min": 0},
        "uses_mobile_app":                {"dtype": "bool",  "nullable": False},
        "uses_online_banking":            {"dtype": "bool",  "nullable": False},
        "digital_channel_frequency":      {"dtype": "int",   "nullable": False, "min": 0},
        "num_products_held":              {"dtype": "int",   "nullable": False, "min": 0},
    }


@dataclass
class ProductSchema:
    """Expected schema for the product catalog matrix."""
    columns = {
        "product_id":            {"dtype": "str",   "nullable": False},
        "product_name":          {"dtype": "str",   "nullable": False},
        "product_category":      {"dtype": "cat",   "nullable": False, "values": PRODUCT_CATEGORIES},
        "product_subcategory":   {"dtype": "cat",   "nullable": False, "values": PRODUCT_SUBCATEGORIES},
        "interest_rate_annual":  {"dtype": "float", "nullable": False, "min": 0, "max": 100},
        "min_amount":            {"dtype": "float", "nullable": False, "min": 0},
        "max_amount":            {"dtype": "float", "nullable": False, "min": 0},
        "max_term_months":       {"dtype": "int",   "nullable": False, "min": 0},
        "min_income_required":   {"dtype": "float", "nullable": False, "min": 0},
        "min_credit_score":      {"dtype": "int",   "nullable": False, "min": 300, "max": 850},
        "annual_fee":            {"dtype": "float", "nullable": False, "min": 0},
        "risk_level":            {"dtype": "cat",   "nullable": False, "values": RISK_LEVELS},
        "has_insurance_included":{"dtype": "bool",  "nullable": False},
        "target_age_min":        {"dtype": "int",   "nullable": False, "min": 18},
        "target_age_max":        {"dtype": "int",   "nullable": False, "max": 100},
        "is_digital_only":       {"dtype": "bool",  "nullable": False},
        "reward_type":           {"dtype": "cat",   "nullable": False, "values": REWARD_TYPES},
        "commission_value":      {"dtype": "float", "nullable": False, "min": 0},
    }


@dataclass
class HoldingsSchema:
    """Expected schema for customer-product holdings matrix."""
    columns = {
        "customer_id":      {"dtype": "str",   "nullable": False},
        "product_id":       {"dtype": "str",   "nullable": False},
        "is_active":        {"dtype": "bool",  "nullable": False},
        "acquisition_date": {"dtype": "date",  "nullable": False},
        "current_balance":  {"dtype": "float", "nullable": True, "min": 0},
    }


@dataclass
class InteractionSchema:
    """Expected schema for the interaction/training labels matrix."""
    columns = {
        "customer_id":      {"dtype": "str",  "nullable": False},
        "product_id":       {"dtype": "str",  "nullable": False},
        "label":            {"dtype": "int",  "nullable": False, "min": 0, "max": 1},
        "interaction_date": {"dtype": "date", "nullable": False},
        "channel":          {"dtype": "cat",  "nullable": False, "values": CHANNELS},
    }


# ── Validation helper ────────────────────────────────────────────────────────

def validate_dataframe(df, schema_class):
    """Validate a pandas DataFrame against a schema definition.

    Returns a list of error strings. Empty list means valid.
    """
    errors = []
    schema = schema_class.columns

    # Check required columns exist
    for col in schema:
        if col not in df.columns:
            errors.append(f"Missing column: {col}")
            continue

        spec = schema[col]

        # Nullability
        if not spec.get("nullable", True) and df[col].isnull().any():
            n_null = int(df[col].isnull().sum())
            errors.append(f"Column '{col}' has {n_null} null values but is not nullable")

        # Categorical values
        if spec["dtype"] == "cat" and "values" in spec:
            invalid = set(df[col].dropna().unique()) - set(spec["values"])
            if invalid:
                errors.append(f"Column '{col}' has invalid values: {invalid}")

        # Numeric range
        if spec["dtype"] in ("int", "float"):
            if "min" in spec and (df[col].dropna() < spec["min"]).any():
                errors.append(f"Column '{col}' has values below minimum {spec['min']}")
            if "max" in spec and (df[col].dropna() > spec["max"]).any():
                errors.append(f"Column '{col}' has values above maximum {spec['max']}")

    return errors
