"""Steps 3-5: Load trained model, generate embeddings, build ANN index, demo inference."""

import sys
import os
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import DATA_RAW, DATA_PROCESSED, DATA_MODELS, TOP_K_DEFAULT

# ═══════════════════════════════════════════════════════════════════════════
# Load the trained model
# ═══════════════════════════════════════════════════════════════════════════
print("Loading trained model ...")
import tensorflow as tf
from src.model.towers import build_two_tower_model

customer_features_all = np.load(DATA_PROCESSED / "customer_features_all.npy")
product_features_all = np.load(DATA_PROCESSED / "product_features_all.npy")

model = build_two_tower_model(customer_features_all.shape[1], product_features_all.shape[1])
model.load_weights(DATA_MODELS / "best_model.keras")
print(f"Model loaded. Inputs: {[inp.shape for inp in model.inputs]}")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: Generate embeddings (build fresh towers and copy weights)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 3: GENERATING EMBEDDINGS")
print("=" * 70)

from src.inference.embedding_extractor import save_embeddings
from src.model.towers import build_customer_tower, build_product_tower

customers = pd.read_csv(DATA_RAW / "customers.csv")
products = pd.read_csv(DATA_RAW / "products.csv")

# Build fresh standalone towers and copy weights from the trained model
print("  Building standalone product tower ...")
prod_inp, prod_emb_out = build_product_tower(product_features_all.shape[1])
product_tower = tf.keras.Model(inputs=prod_inp, outputs=prod_emb_out, name="product_tower_standalone")
for layer in product_tower.layers:
    try:
        trained_layer = model.get_layer(layer.name)
        layer.set_weights(trained_layer.get_weights())
    except (ValueError, Exception):
        pass  # Input/Lambda layers have no weights

print("  Building standalone customer tower ...")
cust_inp, cust_emb_out = build_customer_tower(customer_features_all.shape[1])
customer_tower = tf.keras.Model(inputs=cust_inp, outputs=cust_emb_out, name="customer_tower_standalone")
for layer in customer_tower.layers:
    try:
        trained_layer = model.get_layer(layer.name)
        layer.set_weights(trained_layer.get_weights())
    except (ValueError, Exception):
        pass

print("  Predicting product embeddings ...")
prod_emb = product_tower.predict(product_features_all, verbose=0)
print("  Predicting customer embeddings ...")
cust_emb = customer_tower.predict(customer_features_all, batch_size=1024, verbose=0)

emb_cols = [f"emb_{i}" for i in range(prod_emb.shape[1])]
product_emb_df = pd.DataFrame(prod_emb, columns=emb_cols)
product_emb_df.insert(0, "product_id", products["product_id"].tolist())

customer_emb_df = pd.DataFrame(cust_emb, columns=emb_cols)
customer_emb_df.insert(0, "customer_id", customers["customer_id"].tolist())

save_embeddings(product_emb_df, customer_emb_df)
print(f"  Product embeddings: {prod_emb.shape}")
print(f"  Customer embeddings: {cust_emb.shape}")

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
# STEP 5: Demo inference
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 5: DEMO INFERENCE - TOP-5 RECOMMENDATIONS")
print("=" * 70)

holdings = pd.read_csv(DATA_RAW / "holdings.csv")
product_lookup = products.set_index("product_id")[["product_name", "product_category", "product_subcategory"]].to_dict("index")

np.random.seed(42)
sample_ids = np.random.choice(customers["customer_id"].values, size=5, replace=False)
emb_cols = [c for c in customer_emb_df.columns if c.startswith("emb_")]

for cid in sample_ids:
    cust_row = customers[customers["customer_id"] == cid].iloc[0]
    cust_emb_row = customer_emb_df[customer_emb_df["customer_id"] == cid]
    if cust_emb_row.empty:
        continue
    cust_embedding = cust_emb_row[emb_cols].values.flatten()

    held = set(holdings[(holdings["customer_id"] == cid) & (holdings["is_active"] == True)]["product_id"].tolist())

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
