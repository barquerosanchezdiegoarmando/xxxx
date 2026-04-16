"""Run the full pipeline: train model, evaluate, generate embeddings, build ANN index, demo inference."""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import DATA_RAW, DATA_PROCESSED, DATA_MODELS, TOP_K_DEFAULT

# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: Train the model
# ═══════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("STEP 1: TRAINING THE TWO TOWER MODEL")
print("=" * 70)

from src.model.training import load_processed_data, train_model

data = load_processed_data()
model, history = train_model(
    customer_feature_dim=data["X_train_customer"].shape[1],
    product_feature_dim=data["X_train_product"].shape[1],
    X_train_customer=data["X_train_customer"],
    X_train_product=data["X_train_product"],
    y_train=data["y_train"],
    X_val_customer=data["X_val_customer"],
    X_val_product=data["X_val_product"],
    y_val=data["y_val"],
)
print("\nTraining complete.")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: Evaluate on test set
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 2: EVALUATION ON TEST SET")
print("=" * 70)

from src.model.evaluation import evaluate_global
from sklearn.metrics import roc_auc_score

y_pred_test = model.predict(
    [data["X_test_customer"], data["X_test_product"]],
    batch_size=512
).flatten()

# Global metrics
auc = roc_auc_score(data["y_test"], y_pred_test)
print(f"\nTest AUC-ROC: {auc:.4f}")

# Accuracy at threshold 0.5
y_binary = (y_pred_test > 0.5).astype(int)
accuracy = (y_binary == data["y_test"]).mean()
print(f"Test Accuracy (threshold=0.5): {accuracy:.4f}")

# Score distribution
print(f"\nPrediction score distribution:")
print(f"  Min:    {y_pred_test.min():.4f}")
print(f"  Max:    {y_pred_test.max():.4f}")
print(f"  Mean:   {y_pred_test.mean():.4f}")
print(f"  Median: {np.median(y_pred_test):.4f}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: Generate embeddings
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 3: GENERATING EMBEDDINGS")
print("=" * 70)

from src.inference.embedding_extractor import (
    generate_product_embeddings,
    generate_customer_embeddings,
    save_embeddings,
)

# Load raw data for IDs
customers = pd.read_csv(DATA_RAW / "customers.csv")
products = pd.read_csv(DATA_RAW / "products.csv")

# Load full feature matrices
customer_features_all = np.load(DATA_PROCESSED / "customer_features_all.npy")
product_features_all = np.load(DATA_PROCESSED / "product_features_all.npy")

product_emb_df = generate_product_embeddings(
    model, product_features_all, products["product_id"].tolist()
)
customer_emb_df = generate_customer_embeddings(
    model, customer_features_all, customers["customer_id"].tolist()
)
save_embeddings(product_emb_df, customer_emb_df)

# ═══════════════════════════════════════════════════════════════════════════
# STEP 4: Build ANN index
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 4: BUILDING ANNOY INDEX")
print("=" * 70)

from src.inference.ann_index import ProductANNIndex

ann_index = ProductANNIndex()
ann_index.build(product_emb_df)
ann_index.save()

# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: Demo inference - recommend for sample customers
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 5: DEMO INFERENCE - TOP-5 RECOMMENDATIONS")
print("=" * 70)

holdings = pd.read_csv(DATA_RAW / "holdings.csv")
product_lookup = products.set_index("product_id")[["product_name", "product_category", "product_subcategory"]].to_dict("index")

# Pick 5 diverse sample customers
np.random.seed(42)
sample_ids = np.random.choice(customers["customer_id"].values, size=5, replace=False)

emb_cols = [c for c in customer_emb_df.columns if c.startswith("emb_")]

for cid in sample_ids:
    cust_row = customers[customers["customer_id"] == cid].iloc[0]
    cust_emb_row = customer_emb_df[customer_emb_df["customer_id"] == cid]
    if cust_emb_row.empty:
        continue
    cust_embedding = cust_emb_row[emb_cols].values.flatten()

    # Get held products
    held = set(holdings[(holdings["customer_id"] == cid) & (holdings["is_active"] == True)]["product_id"].tolist())

    # Get recommendations
    recs = ann_index.get_top_k(
        cust_embedding,
        k=TOP_K_DEFAULT,
        held_product_ids=held,
        eligible_filter={
            "monthly_income": cust_row["monthly_income"],
            "credit_score": cust_row["credit_score"],
            "age": cust_row["age"],
        },
        products_df=products,
    )

    print(f"\n{'─' * 60}")
    print(f"Customer {cid}: age={cust_row['age']}, income=${cust_row['monthly_income']:,.0f}, "
          f"credit={cust_row['credit_score']}, products_held={len(held)}")
    print(f"  Currently holds: {held}")
    print(f"  Top-{TOP_K_DEFAULT} Recommendations:")
    for rank, (pid, score) in enumerate(recs, 1):
        info = product_lookup.get(pid, {})
        name = info.get("product_name", pid)
        cat = info.get("product_category", "?")
        print(f"    {rank}. {name} [{cat}] (score: {score:.4f})")

print("\n" + "=" * 70)
print("PIPELINE COMPLETE")
print("=" * 70)

# Save model explicitly
DATA_MODELS.mkdir(parents=True, exist_ok=True)
model.save(str(DATA_MODELS / "two_tower_final.keras"))
print(f"Final model saved to {DATA_MODELS / 'two_tower_final.keras'}")
