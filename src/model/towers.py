"""Two Tower model architecture for Banking Next Best Offer.

Adapted from the reference two-tower-retrieval-recommendation-model-training.ipynb:
  - Original: Input → Dense(linear) → L2Norm → Dot
  - Banking MVP: Input → Dense(ReLU) → BN+Dropout → Dense(ReLU) → Dense(linear) → L2Norm → Dot

Both towers project their inputs into a shared 32-dimensional embedding space.
Cosine similarity (via dot product on L2-normalized vectors) scores relevance.
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Dropout, BatchNormalization, Lambda, Dot,
)
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    EMBEDDING_DIM, CUSTOMER_TOWER_LAYERS, PRODUCT_TOWER_LAYERS,
    DROPOUT_RATE, USE_BATCH_NORM,
)


def _build_tower(
    input_dim: int,
    hidden_layers: list,
    embedding_dim: int,
    name_prefix: str,
) -> tuple:
    """Build one tower of the two-tower model.

    Returns (input_tensor, normalized_embedding_tensor).
    """
    inp = Input(shape=(input_dim,), name=f"input_{name_prefix}")
    x = inp

    for i, units in enumerate(hidden_layers):
        x = Dense(units, activation="relu", name=f"{name_prefix}_dense_{i}")(x)
        if USE_BATCH_NORM:
            x = BatchNormalization(name=f"{name_prefix}_bn_{i}")(x)
        x = Dropout(DROPOUT_RATE, name=f"{name_prefix}_dropout_{i}")(x)

    # Final embedding layer (linear activation, then L2 normalize)
    x = Dense(embedding_dim, activation="linear", name=f"{name_prefix}_embedding")(x)
    x = Lambda(lambda v: K.l2_normalize(v, axis=-1), name=f"{name_prefix}_l2norm")(x)

    return inp, x


def build_customer_tower(input_dim: int, embedding_dim: int = EMBEDDING_DIM) -> tuple:
    """Build the Customer Tower.

    Args:
        input_dim: Number of customer features (~74).
        embedding_dim: Output embedding dimension (default 32).

    Returns:
        (input_tensor, embedding_tensor)
    """
    return _build_tower(input_dim, CUSTOMER_TOWER_LAYERS, embedding_dim, "customer")


def build_product_tower(input_dim: int, embedding_dim: int = EMBEDDING_DIM) -> tuple:
    """Build the Product Tower.

    Args:
        input_dim: Number of product features (~34).
        embedding_dim: Output embedding dimension (default 32).

    Returns:
        (input_tensor, embedding_tensor)
    """
    return _build_tower(input_dim, PRODUCT_TOWER_LAYERS, embedding_dim, "product")


def build_two_tower_model(
    customer_input_dim: int,
    product_input_dim: int,
    embedding_dim: int = EMBEDDING_DIM,
) -> Model:
    """Build the complete Two Tower model.

    Architecture:
        Customer features → Customer Tower → 32-d embedding ─┐
                                                               ├→ Dot (cosine sim) → [0,1]
        Product features  → Product Tower  → 32-d embedding ─┘

    Args:
        customer_input_dim: Number of customer features.
        product_input_dim: Number of product features.
        embedding_dim: Shared embedding dimension.

    Returns:
        Compiled Keras Model with two inputs and one output.
    """
    cust_input, cust_emb = build_customer_tower(customer_input_dim, embedding_dim)
    prod_input, prod_emb = build_product_tower(product_input_dim, embedding_dim)

    # Cosine similarity via dot product on L2-normalized vectors
    # Output range: [-1, 1] but practically [0, 1] for our data
    cosine_sim = Dot(axes=1, normalize=False, name="cosine_similarity")(
        [cust_emb, prod_emb]
    )
    # Note: normalize=False because we already L2-normalized both embeddings.
    # The dot product of unit vectors IS cosine similarity.

    model = Model(
        inputs=[cust_input, prod_input],
        outputs=cosine_sim,
        name="two_tower_nbo",
    )
    return model


def extract_customer_tower(model: Model) -> Model:
    """Extract the Customer Tower sub-model for embedding generation.

    Args:
        model: The full two-tower model.

    Returns:
        Model that takes customer features and outputs 32-d embeddings.
    """
    customer_input = model.inputs[0]  # first input is customer
    customer_embedding = model.get_layer("customer_l2norm").output
    return Model(inputs=customer_input, outputs=customer_embedding, name="customer_tower")


def extract_product_tower(model: Model) -> Model:
    """Extract the Product Tower sub-model for embedding generation.

    Args:
        model: The full two-tower model.

    Returns:
        Model that takes product features and outputs 32-d embeddings.
    """
    product_input = model.inputs[1]  # second input is product
    product_embedding = model.get_layer("product_l2norm").output
    return Model(inputs=product_input, outputs=product_embedding, name="product_tower")
