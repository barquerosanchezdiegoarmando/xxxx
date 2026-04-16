"""Evaluation metrics for the Two Tower recommendation model.

Implements ranking metrics commonly used in recommendation systems:
  - Precision@K
  - Recall@K
  - NDCG@K (Normalized Discounted Cumulative Gain)
  - Hit Rate@K
  - AUC-ROC

Also provides per-product-category performance breakdown.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from collections import defaultdict


def precision_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int = 5) -> float:
    """Precision@K: fraction of top-K predictions that are relevant."""
    top_k_indices = np.argsort(y_scores)[::-1][:k]
    return float(y_true[top_k_indices].sum() / k)


def recall_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int = 5) -> float:
    """Recall@K: fraction of relevant items found in top-K."""
    n_relevant = y_true.sum()
    if n_relevant == 0:
        return 0.0
    top_k_indices = np.argsort(y_scores)[::-1][:k]
    return float(y_true[top_k_indices].sum() / n_relevant)


def ndcg_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int = 10) -> float:
    """NDCG@K: Normalized Discounted Cumulative Gain."""
    top_k_indices = np.argsort(y_scores)[::-1][:k]
    gains = y_true[top_k_indices]

    # DCG
    discounts = np.log2(np.arange(1, k + 1) + 1)
    dcg = np.sum(gains / discounts)

    # Ideal DCG
    ideal_gains = np.sort(y_true)[::-1][:k]
    idcg = np.sum(ideal_gains / discounts)

    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def hit_rate_at_k(y_true: np.ndarray, y_scores: np.ndarray, k: int = 5) -> float:
    """Hit Rate@K: 1 if at least one relevant item in top-K, else 0."""
    top_k_indices = np.argsort(y_scores)[::-1][:k]
    return float(y_true[top_k_indices].sum() > 0)


def evaluate_ranking_per_user(
    customer_ids: np.ndarray,
    y_true: np.ndarray,
    y_scores: np.ndarray,
    k_values: list = [5, 10],
) -> dict:
    """Compute per-user ranking metrics averaged across all users.

    Args:
        customer_ids: Array of customer IDs aligned with y_true/y_scores.
        y_true: Binary relevance labels.
        y_scores: Model predicted scores.
        k_values: List of K values to compute metrics for.

    Returns:
        Dict of metric_name -> value.
    """
    user_groups = defaultdict(list)
    for i, uid in enumerate(customer_ids):
        user_groups[uid].append(i)

    results = {f"precision@{k}": [] for k in k_values}
    results.update({f"recall@{k}": [] for k in k_values})
    results.update({f"ndcg@{k}": [] for k in k_values})
    results.update({f"hit_rate@{k}": [] for k in k_values})

    for uid, indices in user_groups.items():
        idx = np.array(indices)
        yt = y_true[idx]
        ys = y_scores[idx]

        if len(yt) < 2 or yt.sum() == 0:
            continue  # skip users with no positives or too few items

        for k in k_values:
            results[f"precision@{k}"].append(precision_at_k(yt, ys, k))
            results[f"recall@{k}"].append(recall_at_k(yt, ys, k))
            results[f"ndcg@{k}"].append(ndcg_at_k(yt, ys, k))
            results[f"hit_rate@{k}"].append(hit_rate_at_k(yt, ys, k))

    return {name: float(np.mean(vals)) for name, vals in results.items() if vals}


def evaluate_global(y_true: np.ndarray, y_scores: np.ndarray) -> dict:
    """Compute global (non-per-user) metrics.

    Returns:
        Dict with AUC-ROC and global ranking metrics.
    """
    results = {}

    # AUC-ROC
    if len(np.unique(y_true)) > 1:
        results["auc_roc"] = float(roc_auc_score(y_true, y_scores))

    # Global ranking metrics
    for k in [5, 10]:
        results[f"global_precision@{k}"] = precision_at_k(y_true, y_scores, k)
        results[f"global_ndcg@{k}"] = ndcg_at_k(y_true, y_scores, k)

    return results


def evaluate_per_category(
    product_ids: np.ndarray,
    product_categories: dict,  # product_id -> category
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> pd.DataFrame:
    """Break down AUC-ROC by product category.

    Args:
        product_ids: Array of product IDs aligned with y_true/y_scores.
        product_categories: Mapping from product_id to category name.
        y_true: Binary labels.
        y_scores: Model scores.

    Returns:
        DataFrame with per-category AUC-ROC and sample counts.
    """
    rows = []
    categories = defaultdict(lambda: {"y_true": [], "y_scores": []})

    for i, pid in enumerate(product_ids):
        cat = product_categories.get(pid, "Unknown")
        categories[cat]["y_true"].append(y_true[i])
        categories[cat]["y_scores"].append(y_scores[i])

    for cat, data in sorted(categories.items()):
        yt = np.array(data["y_true"])
        ys = np.array(data["y_scores"])
        n_pos = int(yt.sum())
        n_neg = int(len(yt) - n_pos)
        auc = float(roc_auc_score(yt, ys)) if n_pos > 0 and n_neg > 0 else None

        rows.append({
            "category": cat,
            "n_samples": len(yt),
            "n_positive": n_pos,
            "positive_rate": float(n_pos / len(yt)),
            "auc_roc": auc,
        })

    return pd.DataFrame(rows)
