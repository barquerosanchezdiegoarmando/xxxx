"""Extract learned embeddings from trained Two Tower sub-models.

After training, each tower can independently produce embeddings:
  - Customer Tower: customer features → 32-dim embedding
  - Product Tower:  product features  → 32-dim embedding

These embeddings are used for ANN-based retrieval.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DATA_MODELS, DATA_PROCESSED
from src.model.towers import extract_customer_tower, extract_product_tower


def generate_product_embeddings(
    model: tf.keras.Model,
    product_features: np.ndarray,
    product_ids: list,
) -> pd.DataFrame:
    """Generate embeddings for all products using the Product Tower.

    Args:
        model: The full trained two-tower model.
        product_features: Array of shape (n_products, product_dim).
        product_ids: List of product IDs aligned with features.

    Returns:
        DataFrame with columns: product_id, emb_0, emb_1, ..., emb_31
    """
    product_tower = extract_product_tower(model)
    embeddings = product_tower.predict(product_features, verbose=0)

    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    df = pd.DataFrame(embeddings, columns=emb_cols)
    df.insert(0, "product_id", product_ids)
    return df


def generate_customer_embeddings(
    model: tf.keras.Model,
    customer_features: np.ndarray,
    customer_ids: list,
    batch_size: int = 1024,
) -> pd.DataFrame:
    """Generate embeddings for customers using the Customer Tower.

    Args:
        model: The full trained two-tower model.
        customer_features: Array of shape (n_customers, customer_dim).
        customer_ids: List of customer IDs aligned with features.
        batch_size: Batch size for prediction.

    Returns:
        DataFrame with columns: customer_id, emb_0, emb_1, ..., emb_31
    """
    customer_tower = extract_customer_tower(model)
    embeddings = customer_tower.predict(customer_features, batch_size=batch_size, verbose=0)

    emb_cols = [f"emb_{i}" for i in range(embeddings.shape[1])]
    df = pd.DataFrame(embeddings, columns=emb_cols)
    df.insert(0, "customer_id", customer_ids)
    return df


def save_embeddings(
    product_embeddings: pd.DataFrame,
    customer_embeddings: pd.DataFrame,
    output_dir: Path = DATA_MODELS,
):
    """Save embedding DataFrames to CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    product_embeddings.to_csv(output_dir / "product_embeddings.csv", index=False)
    customer_embeddings.to_csv(output_dir / "customer_embeddings.csv", index=False)
    print(f"Saved embeddings to {output_dir}/")
    print(f"  Products:  {len(product_embeddings)} embeddings")
    print(f"  Customers: {len(customer_embeddings)} embeddings")


def load_embeddings(input_dir: Path = DATA_MODELS) -> tuple:
    """Load saved embedding DataFrames."""
    product_emb = pd.read_csv(input_dir / "product_embeddings.csv")
    customer_emb = pd.read_csv(input_dir / "customer_embeddings.csv")
    return product_emb, customer_emb
