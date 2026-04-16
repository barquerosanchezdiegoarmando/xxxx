"""Approximate Nearest Neighbor index for fast product retrieval.

Uses Annoy (same library as the reference notebooks) to build an index of
product embeddings and retrieve top-K recommendations for a customer embedding.

Pattern from reference: 32-dim dot product, 100 trees.
"""

import numpy as np
import pandas as pd
from annoy import AnnoyIndex
from pathlib import Path
from typing import Optional

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import EMBEDDING_DIM, ANNOY_N_TREES, ANNOY_METRIC, TOP_K_DEFAULT, DATA_MODELS


class ProductANNIndex:
    """Annoy-based index for fast product retrieval."""

    def __init__(self, embedding_dim: int = EMBEDDING_DIM, metric: str = ANNOY_METRIC):
        self.embedding_dim = embedding_dim
        self.metric = metric
        self.index = AnnoyIndex(embedding_dim, metric)
        self.product_ids = []
        self._is_built = False

    def build(
        self,
        product_embeddings: pd.DataFrame,
        n_trees: int = ANNOY_N_TREES,
    ):
        """Build the Annoy index from product embeddings.

        Args:
            product_embeddings: DataFrame with product_id + emb_0..emb_31 columns.
            n_trees: Number of trees for the index (more = slower build, better accuracy).
        """
        emb_cols = [c for c in product_embeddings.columns if c.startswith("emb_")]
        self.product_ids = product_embeddings["product_id"].tolist()

        for i, row in product_embeddings.iterrows():
            vec = row[emb_cols].values.astype(float)
            self.index.add_item(i, vec)

        self.index.build(n_trees)
        self._is_built = True
        print(f"Built Annoy index: {len(self.product_ids)} products, {n_trees} trees, {self.metric} metric")

    def get_top_k(
        self,
        customer_embedding: np.ndarray,
        k: int = TOP_K_DEFAULT,
        held_product_ids: Optional[set] = None,
        eligible_filter: Optional[dict] = None,
        products_df: Optional[pd.DataFrame] = None,
    ) -> list:
        """Retrieve top-K product recommendations for a customer.

        Args:
            customer_embedding: 1D array of shape (embedding_dim,).
            k: Number of recommendations to return.
            held_product_ids: Set of product_ids the customer already holds (excluded).
            eligible_filter: Dict with customer attributes for eligibility filtering
                             e.g. {"monthly_income": 3000, "credit_score": 650, "age": 35}
            products_df: Product catalog DataFrame (needed if eligible_filter is set).

        Returns:
            List of (product_id, distance) tuples, best first.
        """
        if not self._is_built:
            raise RuntimeError("Call build() before get_top_k()")

        # Retrieve more candidates than k to account for filtering
        n_candidates = min(len(self.product_ids), k * 3)
        indices, distances = self.index.get_nns_by_vector(
            customer_embedding.flatten(), n_candidates, include_distances=True
        )

        results = []
        prod_lookup = None
        if eligible_filter and products_df is not None:
            prod_lookup = products_df.set_index("product_id")

        for idx, dist in zip(indices, distances):
            pid = self.product_ids[idx]

            # Filter out already-held products
            if held_product_ids and pid in held_product_ids:
                continue

            # Eligibility check
            if prod_lookup is not None and pid in prod_lookup.index:
                p = prod_lookup.loc[pid]
                ef = eligible_filter
                if ef.get("monthly_income", float("inf")) < p.get("min_income_required", 0):
                    continue
                if ef.get("credit_score", 999) < p.get("min_credit_score", 0):
                    continue
                if ef.get("age", 99) < p.get("target_age_min", 0):
                    continue
                if ef.get("age", 0) > p.get("target_age_max", 100):
                    continue

            results.append((pid, float(dist)))
            if len(results) >= k:
                break

        return results

    def save(self, path: Path = DATA_MODELS):
        """Save the Annoy index and product ID mapping."""
        path.mkdir(parents=True, exist_ok=True)
        self.index.save(str(path / "product_ann.tree"))
        pd.Series(self.product_ids).to_csv(path / "product_ann_ids.csv", index=False, header=False)
        print(f"Saved Annoy index to {path}/")

    def load(self, path: Path = DATA_MODELS):
        """Load a previously saved Annoy index."""
        self.index.load(str(path / "product_ann.tree"))
        self.product_ids = pd.read_csv(
            path / "product_ann_ids.csv", header=None
        )[0].tolist()
        self._is_built = True
        print(f"Loaded Annoy index: {len(self.product_ids)} products")
