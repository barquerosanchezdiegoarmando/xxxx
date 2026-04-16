"""Customer Tower feature engineering pipeline.

Transforms raw customer data into a fixed-length numerical feature vector
suitable for the Customer Tower input layer.

Output dimensions (approximate):
  - 12 numerical (scaled)
  -  2 boolean
  - ~25 one-hot categorical (gender 3 + marital 4 + education 5 + occupation 5 + region 10)
  - N_products binary holdings vector
  ≈ 74 dimensions (with 35 products)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from pathlib import Path
import joblib

import sys, os
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    CUSTOMER_NUMERICAL_COLS, CUSTOMER_CATEGORICAL_COLS,
    CUSTOMER_BOOLEAN_COLS, DATA_PROCESSED,
)


class CustomerFeatureTransformer:
    """Fit/transform pipeline for customer features."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self._is_fitted = False
        self.product_ids = None  # set during fit to track holdings vector order

    def fit(self, customers: pd.DataFrame, products: pd.DataFrame,
            holdings: pd.DataFrame) -> "CustomerFeatureTransformer":
        """Fit scalers and encoders on the customer data."""
        self.scaler.fit(customers[CUSTOMER_NUMERICAL_COLS])
        self.encoder.fit(customers[CUSTOMER_CATEGORICAL_COLS])
        self.product_ids = sorted(products["product_id"].unique().tolist())
        self._is_fitted = True
        return self

    def transform(self, customers: pd.DataFrame,
                  holdings: pd.DataFrame) -> np.ndarray:
        """Transform customers into numerical feature matrix.

        Returns: np.ndarray of shape (n_customers, feature_dim)
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before transform()")

        # 1. Numerical features (scaled)
        num_features = self.scaler.transform(customers[CUSTOMER_NUMERICAL_COLS])

        # 2. Boolean features (as float)
        bool_features = customers[CUSTOMER_BOOLEAN_COLS].astype(float).values

        # 3. Categorical features (one-hot)
        cat_features = self.encoder.transform(customers[CUSTOMER_CATEGORICAL_COLS])

        # 4. Holdings vector (binary: which products does each customer hold?)
        holdings_active = holdings[holdings["is_active"] == True]
        customer_product_map = (
            holdings_active.groupby("customer_id")["product_id"]
            .apply(set).to_dict()
        )
        holdings_matrix = np.zeros((len(customers), len(self.product_ids)))
        cid_to_idx = {cid: i for i, cid in enumerate(customers["customer_id"])}
        pid_to_idx = {pid: j for j, pid in enumerate(self.product_ids)}

        for cid, pids in customer_product_map.items():
            if cid in cid_to_idx:
                row = cid_to_idx[cid]
                for pid in pids:
                    if pid in pid_to_idx:
                        holdings_matrix[row, pid_to_idx[pid]] = 1.0

        # Concatenate all
        features = np.hstack([num_features, bool_features, cat_features, holdings_matrix])
        return features.astype(np.float32)

    def get_feature_names(self) -> list:
        """Return ordered list of feature names."""
        names = list(CUSTOMER_NUMERICAL_COLS)
        names += CUSTOMER_BOOLEAN_COLS
        names += list(self.encoder.get_feature_names_out(CUSTOMER_CATEGORICAL_COLS))
        names += [f"holds_{pid}" for pid in self.product_ids]
        return names

    def save(self, path: Path = DATA_PROCESSED):
        """Persist the fitted transformer."""
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "scaler": self.scaler,
            "encoder": self.encoder,
            "product_ids": self.product_ids,
        }, path / "customer_transformer.joblib")

    @classmethod
    def load(cls, path: Path = DATA_PROCESSED) -> "CustomerFeatureTransformer":
        """Load a previously fitted transformer."""
        data = joblib.load(path / "customer_transformer.joblib")
        obj = cls()
        obj.scaler = data["scaler"]
        obj.encoder = data["encoder"]
        obj.product_ids = data["product_ids"]
        obj._is_fitted = True
        return obj
