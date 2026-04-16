"""Product Tower feature engineering pipeline.

Transforms raw product catalog data into a fixed-length numerical feature vector
suitable for the Product Tower input layer.

Output dimensions (approximate):
  - 10 numerical (scaled)
  -  2 boolean
  - ~22 one-hot categorical (category 8 + subcategory ~13 + risk 3 + reward 4)
  ≈ 34 dimensions
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from pathlib import Path
import joblib

import sys, os
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    PRODUCT_NUMERICAL_COLS, PRODUCT_CATEGORICAL_COLS,
    PRODUCT_BOOLEAN_COLS, DATA_PROCESSED,
)


class ProductFeatureTransformer:
    """Fit/transform pipeline for product features."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self._is_fitted = False

    def fit(self, products: pd.DataFrame) -> "ProductFeatureTransformer":
        """Fit scalers and encoders on the product catalog."""
        self.scaler.fit(products[PRODUCT_NUMERICAL_COLS])
        self.encoder.fit(products[PRODUCT_CATEGORICAL_COLS])
        self._is_fitted = True
        return self

    def transform(self, products: pd.DataFrame) -> np.ndarray:
        """Transform products into numerical feature matrix.

        Returns: np.ndarray of shape (n_products, feature_dim)
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before transform()")

        # 1. Numerical features (scaled)
        num_features = self.scaler.transform(products[PRODUCT_NUMERICAL_COLS])

        # 2. Boolean features (as float)
        bool_features = products[PRODUCT_BOOLEAN_COLS].astype(float).values

        # 3. Categorical features (one-hot)
        cat_features = self.encoder.transform(products[PRODUCT_CATEGORICAL_COLS])

        features = np.hstack([num_features, bool_features, cat_features])
        return features.astype(np.float32)

    def get_feature_names(self) -> list:
        """Return ordered list of feature names."""
        names = list(PRODUCT_NUMERICAL_COLS)
        names += PRODUCT_BOOLEAN_COLS
        names += list(self.encoder.get_feature_names_out(PRODUCT_CATEGORICAL_COLS))
        return names

    def save(self, path: Path = DATA_PROCESSED):
        """Persist the fitted transformer."""
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "scaler": self.scaler,
            "encoder": self.encoder,
        }, path / "product_transformer.joblib")

    @classmethod
    def load(cls, path: Path = DATA_PROCESSED) -> "ProductFeatureTransformer":
        """Load a previously fitted transformer."""
        data = joblib.load(path / "product_transformer.joblib")
        obj = cls()
        obj.scaler = data["scaler"]
        obj.encoder = data["encoder"]
        obj._is_fitted = True
        return obj
