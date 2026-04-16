"""Build the training dataset by combining customer & product features with labels.

Handles:
  - Merging features with interaction labels
  - Train / validation / test split (stratified by label)
  - Saving processed numpy arrays for model consumption
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

import sys, os
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED, DATA_PROCESSED, DATA_RAW,
)
from src.features.customer_features import CustomerFeatureTransformer
from src.features.product_features import ProductFeatureTransformer


def build_training_data(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    holdings: pd.DataFrame,
    interactions: pd.DataFrame,
    output_dir: Path = DATA_PROCESSED,
) -> dict:
    """End-to-end feature engineering + dataset assembly.

    Returns dict with keys:
        X_train_customer, X_train_product, y_train,
        X_val_customer,   X_val_product,   y_val,
        X_test_customer,  X_test_product,  y_test,
        customer_feature_dim, product_feature_dim
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Fit & transform features ──────────────────────────────────────
    print("Fitting customer feature transformer ...")
    cust_transformer = CustomerFeatureTransformer()
    cust_transformer.fit(customers, products, holdings)
    customer_features = cust_transformer.transform(customers, holdings)
    cust_transformer.save(output_dir)

    print("Fitting product feature transformer ...")
    prod_transformer = ProductFeatureTransformer()
    prod_transformer.fit(products)
    product_features = prod_transformer.transform(products)
    prod_transformer.save(output_dir)

    print(f"  Customer feature dim: {customer_features.shape[1]}")
    print(f"  Product feature dim:  {product_features.shape[1]}")

    # ── 2. Create lookup maps ────────────────────────────────────────────
    cust_id_to_idx = {cid: i for i, cid in enumerate(customers["customer_id"])}
    prod_id_to_idx = {pid: i for i, pid in enumerate(products["product_id"])}

    # ── 3. Build aligned feature matrices from interactions ──────────────
    valid_mask = (
        interactions["customer_id"].isin(cust_id_to_idx)
        & interactions["product_id"].isin(prod_id_to_idx)
    )
    interactions_valid = interactions[valid_mask].reset_index(drop=True)

    cust_indices = interactions_valid["customer_id"].map(cust_id_to_idx).values
    prod_indices = interactions_valid["product_id"].map(prod_id_to_idx).values

    X_customer = customer_features[cust_indices]
    X_product = product_features[prod_indices]
    y = interactions_valid["label"].values.astype(np.float32)

    print(f"  Total interaction samples: {len(y):,}")
    print(f"  Positive rate: {y.mean():.2%}")

    # ── 4. Train / Val / Test split (stratified) ─────────────────────────
    val_test_ratio = VAL_RATIO + TEST_RATIO
    X_cust_train, X_cust_temp, X_prod_train, X_prod_temp, y_train, y_temp = \
        train_test_split(
            X_customer, X_product, y,
            test_size=val_test_ratio,
            random_state=RANDOM_SEED,
            stratify=y,
        )

    relative_test = TEST_RATIO / val_test_ratio
    X_cust_val, X_cust_test, X_prod_val, X_prod_test, y_val, y_test = \
        train_test_split(
            X_cust_temp, X_prod_temp, y_temp,
            test_size=relative_test,
            random_state=RANDOM_SEED,
            stratify=y_temp,
        )

    print(f"  Train:      {len(y_train):>8,} samples (pos rate {y_train.mean():.2%})")
    print(f"  Validation: {len(y_val):>8,} samples (pos rate {y_val.mean():.2%})")
    print(f"  Test:       {len(y_test):>8,} samples (pos rate {y_test.mean():.2%})")

    # ── 5. Save processed data ───────────────────────────────────────────
    np.save(output_dir / "X_train_customer.npy", X_cust_train)
    np.save(output_dir / "X_train_product.npy", X_prod_train)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "X_val_customer.npy", X_cust_val)
    np.save(output_dir / "X_val_product.npy", X_prod_val)
    np.save(output_dir / "y_val.npy", y_val)
    np.save(output_dir / "X_test_customer.npy", X_cust_test)
    np.save(output_dir / "X_test_product.npy", X_prod_test)
    np.save(output_dir / "y_test.npy", y_test)

    # Also save raw feature matrices and feature names for analysis
    np.save(output_dir / "customer_features_all.npy", customer_features)
    np.save(output_dir / "product_features_all.npy", product_features)

    import json
    with open(output_dir / "feature_names.json", "w") as f:
        json.dump({
            "customer_features": cust_transformer.get_feature_names(),
            "product_features": prod_transformer.get_feature_names(),
        }, f, indent=2)

    print(f"\nProcessed data saved to {output_dir}/")

    return {
        "X_train_customer": X_cust_train, "X_train_product": X_prod_train, "y_train": y_train,
        "X_val_customer": X_cust_val,     "X_val_product": X_prod_val,     "y_val": y_val,
        "X_test_customer": X_cust_test,   "X_test_product": X_prod_test,   "y_test": y_test,
        "customer_feature_dim": customer_features.shape[1],
        "product_feature_dim": product_features.shape[1],
    }


if __name__ == "__main__":
    customers = pd.read_csv(DATA_RAW / "customers.csv")
    products = pd.read_csv(DATA_RAW / "products.csv")
    holdings = pd.read_csv(DATA_RAW / "holdings.csv")
    interactions = pd.read_csv(DATA_RAW / "interactions.csv")
    build_training_data(customers, products, holdings, interactions)
