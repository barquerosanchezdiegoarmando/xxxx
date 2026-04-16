"""Generate realistic synthetic banking data for the Two Tower MVP.

Produces four CSV files in data/raw/:
  - customers.csv      (10K customers)
  - products.csv       (35 financial products)
  - holdings.csv       (customer-product holdings, avg 3-5 per customer)
  - interactions.csv   (positive labels from holdings + negative samples 1:4)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

import sys, os
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    N_CUSTOMERS, N_NEGATIVE_RATIO, RANDOM_SEED,
    DATA_RAW, PRODUCT_CATEGORIES,
)
from src.data.schema import (
    GENDERS, MARITAL_STATUSES, EDUCATION_LEVELS, OCCUPATION_CATEGORIES,
    REGIONS, RISK_LEVELS, REWARD_TYPES, CHANNELS,
    CustomerSchema, ProductSchema, HoldingsSchema, InteractionSchema,
    validate_dataframe,
)

rng = np.random.default_rng(RANDOM_SEED)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. PRODUCT CATALOG
# ═══════════════════════════════════════════════════════════════════════════════

def _build_product_catalog() -> pd.DataFrame:
    """Hand-crafted product catalog with 35 realistic banking products."""
    products = [
        # ── Credit Cards ─────────────────────────────────────────────────
        ("CC_CLASSIC",   "Classic Credit Card",           "CreditCard",   "Classic",   24.9,  500,    5_000,   0, 800,  550, 0,     "Low",    False, 18, 70, False, "None",     20),
        ("CC_GOLD",      "Gold Credit Card",              "CreditCard",   "Gold",      21.9,  1000,  15_000,   0, 1500, 620, 50,    "Low",    False, 21, 65, False, "Points",   45),
        ("CC_PLATINUM",  "Platinum Credit Card",          "CreditCard",   "Platinum",  18.9,  2000,  30_000,   0, 3000, 700, 120,   "Low",    True,  25, 60, False, "Miles",    80),
        ("CC_BLACK",     "Black Credit Card",             "CreditCard",   "Black",     15.9,  5000,  80_000,   0, 6000, 750, 350,   "Low",    True,  30, 60, False, "Cashback", 150),
        ("CC_DIGITAL",   "Digital-Only Credit Card",      "CreditCard",   "Starter",   22.5,  300,    8_000,   0, 600,  500, 0,     "Low",    False, 18, 40, True,  "Cashback", 25),
        # ── House Credits ────────────────────────────────────────────────
        ("HC_FIXED",     "Fixed-Rate Mortgage",           "HouseCredit",  "Fixed",     7.5,   20_000, 500_000, 360, 2500, 680, 0,   "Medium", True,  25, 65, False, "None",     200),
        ("HC_VARIABLE",  "Variable-Rate Mortgage",        "HouseCredit",  "Variable",  6.8,   20_000, 500_000, 360, 2500, 680, 0,   "Medium", True,  25, 65, False, "None",     180),
        ("HC_PREMIUM",   "Premium Home Loan",             "HouseCredit",  "Premium",   6.2,   50_000, 1_000_000,360,5000, 720, 0,   "Medium", True,  30, 60, False, "None",     300),
        ("HC_FIRST",     "First-Time Buyer Mortgage",     "HouseCredit",  "Starter",   7.0,   10_000, 300_000, 360, 1500, 620, 0,   "Medium", True,  22, 45, False, "None",     160),
        # ── Car Loans ────────────────────────────────────────────────────
        ("CL_NEW",       "New Car Loan",                  "CarLoan",      "Standard",  9.5,   5_000,  80_000,  84,  1500, 600, 0,   "Medium", True,  21, 70, False, "None",     90),
        ("CL_USED",      "Used Car Loan",                 "CarLoan",      "Basic",     12.0,  2_000,  40_000,  60,  1000, 550, 0,   "Medium", False, 21, 70, False, "None",     60),
        ("CL_PREMIUM",   "Premium Auto Loan",             "CarLoan",      "Premium",   8.0,   20_000, 150_000, 84,  4000, 700, 0,   "Low",    True,  25, 60, False, "None",     130),
        ("CL_ECO",       "Green Vehicle Loan",            "CarLoan",      "Plus",      7.5,   5_000,  60_000,  72,  1200, 580, 0,   "Low",    True,  21, 55, True,  "None",     70),
        # ── Personal Loans ───────────────────────────────────────────────
        ("PL_BASIC",     "Basic Personal Loan",           "PersonalLoan", "Basic",     15.0,  500,    10_000,  36,  600,  500, 0,    "Medium", False, 18, 70, False, "None",     40),
        ("PL_STANDARD",  "Standard Personal Loan",        "PersonalLoan", "Standard",  12.5,  1_000,  25_000,  60,  1200, 580, 0,   "Medium", False, 21, 65, False, "None",     65),
        ("PL_PLUS",      "Personal Loan Plus",            "PersonalLoan", "Plus",      10.0,  5_000,  50_000,  72,  2500, 650, 0,   "Medium", False, 25, 60, False, "None",     95),
        ("PL_EXPRESS",   "Express Digital Loan",          "PersonalLoan", "Starter",   16.0,  200,    5_000,   24,  400,  480, 0,    "High",   False, 18, 50, True,  "None",     30),
        # ── Savings ──────────────────────────────────────────────────────
        ("SV_BASIC",     "Basic Savings Account",         "Savings",      "Basic",     2.0,   0,      0,       0,   0,    300, 0,    "Low",    False, 18, 90, False, "None",     10),
        ("SV_HIGH",      "High-Yield Savings",            "Savings",      "Plus",      4.5,   1_000,  0,       0,   500,  300, 0,    "Low",    False, 18, 90, False, "None",     25),
        ("SV_DIGITAL",   "Digital Savings Account",       "Savings",      "Starter",   5.0,   0,      0,       0,   0,    300, 0,    "Low",    False, 18, 50, True,  "None",     20),
        ("SV_KIDS",      "Junior Savings Account",        "Savings",      "Classic",   3.5,   0,      0,       0,   0,    300, 0,    "Low",    False, 18, 45, False, "None",     8),
        # ── Insurance ────────────────────────────────────────────────────
        ("IN_LIFE",      "Term Life Insurance",           "Insurance",    "Standard",  0.0,   50_000, 500_000, 240, 1000, 300, 120,  "Low",    False, 25, 65, False, "None",     100),
        ("IN_HOME",      "Home Insurance",                "Insurance",    "Standard",  0.0,   20_000, 300_000, 12,  800,  300, 80,   "Low",    False, 22, 70, False, "None",     55),
        ("IN_AUTO",      "Auto Insurance",                "Insurance",    "Basic",     0.0,   5_000,  80_000,  12,  500,  300, 50,   "Low",    False, 18, 75, False, "None",     35),
        ("IN_HEALTH",    "Supplementary Health Insurance","Insurance",    "Plus",      0.0,   0,      0,       12,  600,  300, 100,  "Low",    False, 18, 70, False, "None",     70),
        # ── Investment ───────────────────────────────────────────────────
        ("IV_CONSERV",   "Conservative Fund",             "Investment",   "Basic",     5.0,   1_000,  0,       0,   500,  300, 30,   "Low",    False, 18, 90, False, "None",     50),
        ("IV_BALANCED",  "Balanced Fund",                 "Investment",   "Standard",  8.0,   2_000,  0,       0,   1000, 500, 40,   "Medium", False, 25, 70, False, "None",     75),
        ("IV_GROWTH",    "Growth Fund",                   "Investment",   "Plus",      12.0,  5_000,  0,       0,   2000, 600, 50,   "High",   False, 25, 60, False, "None",     110),
        ("IV_STOCK",     "Stock Trading Account",         "Investment",   "Premium",   0.0,   1_000,  0,       0,   1500, 550, 60,   "High",   False, 21, 60, True,  "None",     90),
        ("IV_RETIRE",    "Retirement Savings Plan",       "Investment",   "Elite",     6.5,   500,    0,       0,   500,  300, 20,   "Low",    False, 25, 65, False, "None",     65),
        # ── Payroll ──────────────────────────────────────────────────────
        ("PY_BASIC",     "Basic Payroll Account",         "Payroll",      "Basic",     0.5,   0,      0,       0,   0,    300, 0,    "Low",    False, 18, 70, False, "None",     15),
        ("PY_PLUS",      "Payroll Plus Account",          "Payroll",      "Plus",      1.0,   0,      0,       0,   800,  300, 0,    "Low",    False, 21, 65, False, "Cashback", 30),
        ("PY_PREMIUM",   "Premium Payroll Account",       "Payroll",      "Premium",   1.5,   0,      0,       0,   2000, 500, 10,   "Low",    True,  25, 60, False, "Points",   55),
        ("PY_DIGITAL",   "Digital Payroll Account",       "Payroll",      "Starter",   1.2,   0,      0,       0,   0,    300, 0,    "Low",    False, 18, 40, True,  "Cashback", 20),
        ("PY_FREELANCE", "Freelancer Payroll Account",    "Payroll",      "Flexible",  1.0,   0,      0,       0,   0,    300, 5,    "Low",    False, 18, 55, True,  "None",     22),
    ]

    cols = [
        "product_id", "product_name", "product_category", "product_subcategory",
        "interest_rate_annual", "min_amount", "max_amount", "max_term_months",
        "min_income_required", "min_credit_score", "annual_fee", "risk_level",
        "has_insurance_included", "target_age_min", "target_age_max",
        "is_digital_only", "reward_type", "commission_value",
    ]
    return pd.DataFrame(products, columns=cols)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CUSTOMER DATA
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_customers(n: int) -> pd.DataFrame:
    """Generate n customers with correlated realistic features."""
    # -- Occupation drives many downstream features --
    occupations = rng.choice(
        OCCUPATION_CATEGORIES,
        size=n,
        p=[0.50, 0.15, 0.10, 0.10, 0.15],  # Salaried most common
    )

    ages = np.empty(n, dtype=int)
    for i, occ in enumerate(occupations):
        if occ == "Student":
            ages[i] = rng.integers(18, 28)
        elif occ == "Retired":
            ages[i] = rng.integers(55, 85)
        else:
            ages[i] = rng.integers(22, 68)

    # -- Income correlated with occupation & age --
    base_income = {
        "Salaried": 3500, "SelfEmployed": 4000, "Retired": 2000,
        "Student": 600, "Unemployed": 400,
    }
    monthly_income = np.array([
        max(200, rng.normal(base_income[occ] * (1 + 0.01 * (age - 25)), base_income[occ] * 0.4))
        for occ, age in zip(occupations, ages)
    ])

    # -- Credit score correlated with income & tenure --
    tenure_months = np.array([
        rng.integers(1, min(600, max(2, (age - 17) * 12)))
        for age in ages
    ])
    credit_score = np.clip(
        rng.normal(550 + 0.03 * monthly_income + 0.1 * tenure_months, 60),
        300, 850
    ).astype(int)

    # -- Other demographics --
    gender = rng.choice(GENDERS, size=n, p=[0.48, 0.48, 0.04])
    marital_status = np.array([
        rng.choice(MARITAL_STATUSES, p=[0.6, 0.2, 0.1, 0.1]) if age < 30
        else rng.choice(MARITAL_STATUSES, p=[0.2, 0.5, 0.2, 0.1])
        for age in ages
    ])
    education_level = np.array([
        rng.choice(EDUCATION_LEVELS, p=[0.1, 0.4, 0.3, 0.1, 0.1]) if occ in ("Salaried", "SelfEmployed")
        else rng.choice(EDUCATION_LEVELS, p=[0.3, 0.3, 0.1, 0.05, 0.25])
        for occ in occupations
    ])
    region = rng.choice(REGIONS, size=n)

    # -- Financial behavior --
    monthly_expenses = np.clip(rng.normal(monthly_income * 0.6, monthly_income * 0.15), 100, None)
    avg_monthly_balance = np.clip(rng.normal(monthly_income * 1.5, monthly_income * 0.8), 0, None)
    total_savings = np.clip(rng.exponential(monthly_income * 3), 0, None)
    n_transactions = np.clip(rng.poisson(25 + monthly_income / 500), 1, None).astype(int)
    avg_txn_amount = np.clip(monthly_expenses / np.maximum(n_transactions, 1) * rng.uniform(0.5, 2.0, n), 5, None)
    debt_to_income = np.clip(rng.beta(2, 5, n) * 3, 0, 5)

    # -- Digital adoption correlated with age --
    digital_prob = np.clip(1.0 - (ages - 18) / 80, 0.1, 0.95)
    uses_mobile = rng.random(n) < digital_prob
    uses_online = rng.random(n) < (digital_prob * 0.9)
    digital_freq = np.where(
        uses_mobile | uses_online,
        rng.poisson(15 * digital_prob),
        rng.poisson(1, n),
    ).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST_{i:06d}" for i in range(n)],
        "age": ages,
        "gender": gender,
        "marital_status": marital_status,
        "education_level": education_level,
        "occupation_category": occupations,
        "region": region,
        "monthly_income": np.round(monthly_income, 2),
        "monthly_expenses": np.round(monthly_expenses, 2),
        "avg_monthly_balance": np.round(avg_monthly_balance, 2),
        "total_savings": np.round(total_savings, 2),
        "number_of_transactions_monthly": n_transactions,
        "avg_transaction_amount": np.round(avg_txn_amount, 2),
        "credit_score": credit_score,
        "debt_to_income_ratio": np.round(debt_to_income, 4),
        "tenure_months": tenure_months,
        "uses_mobile_app": uses_mobile,
        "uses_online_banking": uses_online,
        "digital_channel_frequency": digital_freq,
        "num_products_held": 0,  # filled after holdings generation
    })
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 3. HOLDINGS GENERATION (with realistic product affinity)
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_holdings(customers: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Assign products to customers with realistic business rules and correlations."""
    product_ids = products["product_id"].tolist()
    # Pre-build dict lookups per column (avoids slow mixed-dtype .loc)
    _idx = products.set_index("product_id")
    p_min_income = _idx["min_income_required"].to_dict()
    p_min_credit = _idx["min_credit_score"].to_dict()
    p_age_min = _idx["target_age_min"].to_dict()
    p_age_max = _idx["target_age_max"].to_dict()
    p_digital_only = _idx["is_digital_only"].to_dict()
    p_category = _idx["product_category"].to_dict()
    p_subcategory = _idx["product_subcategory"].to_dict()
    p_risk = _idx["risk_level"].to_dict()
    p_min_amt = _idx["min_amount"].to_dict()
    p_max_amt = _idx["max_amount"].to_dict()
    del _idx

    rows = []
    base_date = datetime(2024, 1, 1)

    for _, cust in customers.iterrows():
        cid = cust["customer_id"]
        age = cust["age"]
        income = cust["monthly_income"]
        score = cust["credit_score"]
        occ = cust["occupation_category"]
        digital = cust["uses_mobile_app"]
        tenure = cust["tenure_months"]
        marital = cust["marital_status"]

        # Determine how many products (correlated with income & tenure)
        n_base = 2 + int(income / 2000) + int(tenure / 60)
        n_prods = max(1, min(12, int(rng.normal(n_base, 1.5))))

        # Score each product for this customer (affinity)
        eligible = []
        for pid in product_ids:
            # Hard eligibility checks
            if income < p_min_income[pid]:
                continue
            if score < p_min_credit[pid]:
                continue
            if age < p_age_min[pid] or age > p_age_max[pid]:
                continue
            if p_digital_only[pid] and not digital:
                continue

            # Soft affinity score
            affinity = 1.0
            cat = p_category[pid]
            subcat = p_subcategory[pid]

            # Students → basic products, digital
            if occ == "Student":
                if cat in ("HouseCredit", "Insurance") or subcat in ("Premium", "Black", "Elite"):
                    affinity *= 0.05
                if cat in ("CreditCard", "Savings") and subcat in ("Classic", "Starter", "Basic"):
                    affinity *= 3.0

            # Retired → conservative, insurance, savings
            if occ == "Retired":
                if cat in ("Investment",) and p_risk[pid] == "High":
                    affinity *= 0.1
                if cat in ("Insurance", "Savings"):
                    affinity *= 2.5
                if cat == "Investment" and p_risk[pid] == "Low":
                    affinity *= 2.0

            # High income → premium products
            if income > 5000:
                if subcat in ("Platinum", "Black", "Premium", "Elite"):
                    affinity *= 2.0
            elif income < 1500:
                if subcat in ("Basic", "Starter", "Classic"):
                    affinity *= 2.0
                if subcat in ("Platinum", "Black", "Premium"):
                    affinity *= 0.1

            # Married → house credit, life insurance
            if marital == "Married":
                if cat in ("HouseCredit", "Insurance"):
                    affinity *= 1.5

            # Young digital users → digital products
            if age < 35 and digital:
                if p_digital_only[pid]:
                    affinity *= 2.0

            eligible.append((pid, affinity))

        if not eligible:
            # Fallback: give at least a basic savings account
            eligible = [("SV_BASIC", 1.0)]

        # Sample products weighted by affinity
        pids_e = [e[0] for e in eligible]
        affinities = np.array([e[1] for e in eligible])
        probs = affinities / affinities.sum()
        n_to_pick = min(n_prods, len(pids_e))
        chosen = rng.choice(len(pids_e), size=n_to_pick, replace=False, p=probs)

        for idx in chosen:
            pid = pids_e[idx]
            cat = p_category[pid]
            acq_offset = rng.integers(0, max(1, tenure * 30))
            acq_date = base_date - timedelta(days=int(acq_offset))
            balance = 0.0
            if cat in ("HouseCredit", "CarLoan", "PersonalLoan"):
                balance = round(float(rng.uniform(p_min_amt[pid], min(p_max_amt[pid], income * 12))), 2)
            elif cat in ("CreditCard",):
                balance = round(float(rng.uniform(0, p_max_amt[pid] * 0.4)), 2)
            elif cat in ("Savings", "Investment"):
                balance = round(float(rng.exponential(income * 2)), 2)

            rows.append({
                "customer_id": cid,
                "product_id": pid,
                "is_active": True,
                "acquisition_date": acq_date.strftime("%Y-%m-%d"),
                "current_balance": balance,
            })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. INTERACTIONS (positive from holdings + negative sampling)
# ═══════════════════════════════════════════════════════════════════════════════

def _generate_interactions(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    holdings: pd.DataFrame,
    neg_ratio: int = N_NEGATIVE_RATIO,
) -> pd.DataFrame:
    """Build interaction labels: 1 for held products, 0 for negative samples."""
    # Pre-build dict lookups for eligibility (avoids slow mixed-dtype .loc)
    prod_min_income = products.set_index("product_id")["min_income_required"].to_dict()
    prod_min_credit = products.set_index("product_id")["min_credit_score"].to_dict()
    prod_age_min = products.set_index("product_id")["target_age_min"].to_dict()
    prod_age_max = products.set_index("product_id")["target_age_max"].to_dict()

    all_pids = set(products["product_id"])
    base_date = datetime(2025, 1, 1)
    rows = []

    customer_holdings = holdings.groupby("customer_id")["product_id"].apply(set).to_dict()

    for _, cust in customers.iterrows():
        cid = cust["customer_id"]
        held = customer_holdings.get(cid, set())
        c_income = cust["monthly_income"]
        c_credit = cust["credit_score"]
        c_age = cust["age"]

        # Positive samples
        for pid in held:
            channel = rng.choice(CHANNELS, p=[0.25, 0.25, 0.20, 0.15, 0.15])
            offset = rng.integers(0, 365)
            date = base_date - timedelta(days=int(offset))
            rows.append({
                "customer_id": cid,
                "product_id": pid,
                "label": 1,
                "interaction_date": date.strftime("%Y-%m-%d"),
                "channel": channel,
            })

        # Negative samples: eligible products not held
        not_held = all_pids - held
        eligible_negatives = []
        for pid in not_held:
            if (c_income >= prod_min_income[pid]
                and c_credit >= prod_min_credit[pid]
                and c_age >= prod_age_min[pid]
                and c_age <= prod_age_max[pid]):
                eligible_negatives.append(pid)

        n_neg = min(len(eligible_negatives), len(held) * neg_ratio)
        if n_neg > 0 and len(eligible_negatives) > 0:
            neg_pids = rng.choice(eligible_negatives, size=n_neg, replace=False)
            for pid in neg_pids:
                channel = rng.choice(CHANNELS, p=[0.15, 0.20, 0.20, 0.20, 0.25])
                offset = rng.integers(0, 365)
                date = base_date - timedelta(days=int(offset))
                rows.append({
                    "customer_id": cid,
                    "product_id": pid,
                    "label": 0,
                    "interaction_date": date.strftime("%Y-%m-%d"),
                    "channel": channel,
                })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. MAIN GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

def generate_all(output_dir: Path = DATA_RAW, n_customers: int = N_CUSTOMERS):
    """Generate all synthetic datasets and save to output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {n_customers} customers ...")
    customers = _generate_customers(n_customers)

    print("Building product catalog (35 products) ...")
    products = _build_product_catalog()

    print("Generating product holdings ...")
    holdings = _generate_holdings(customers, products)

    # Update num_products_held
    prod_counts = holdings.groupby("customer_id").size()
    customers["num_products_held"] = customers["customer_id"].map(prod_counts).fillna(0).astype(int)

    print(f"Generating interactions (1:{N_NEGATIVE_RATIO} neg ratio) ...")
    interactions = _generate_interactions(customers, products, holdings)

    # Validate
    for df, schema, name in [
        (customers, CustomerSchema, "customers"),
        (products, ProductSchema, "products"),
        (holdings, HoldingsSchema, "holdings"),
        (interactions, InteractionSchema, "interactions"),
    ]:
        errors = validate_dataframe(df, schema)
        if errors:
            print(f"  ⚠ Validation warnings for {name}: {errors}")
        else:
            print(f"  ✓ {name} validated OK")

    # Save
    customers.to_csv(output_dir / "customers.csv", index=False)
    products.to_csv(output_dir / "products.csv", index=False)
    holdings.to_csv(output_dir / "holdings.csv", index=False)
    interactions.to_csv(output_dir / "interactions.csv", index=False)

    print(f"\nSaved to {output_dir}/")
    print(f"  customers:    {len(customers):>8,} rows")
    print(f"  products:     {len(products):>8,} rows")
    print(f"  holdings:     {len(holdings):>8,} rows")
    print(f"  interactions: {len(interactions):>8,} rows")
    print(f"  positive rate: {interactions['label'].mean():.2%}")

    return customers, products, holdings, interactions


if __name__ == "__main__":
    generate_all()
