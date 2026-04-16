"""Training pipeline for the Two Tower model.

Follows the reference pattern: Adam optimizer, binary crossentropy, class weights,
with additions: ReduceLROnPlateau, EarlyStopping, ModelCheckpoint.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
)
from sklearn.utils.class_weight import compute_class_weight
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    LEARNING_RATE, BATCH_SIZE, EPOCHS,
    EARLY_STOPPING_PATIENCE, REDUCE_LR_PATIENCE, REDUCE_LR_FACTOR,
    DATA_MODELS, DATA_PROCESSED,
)
from src.model.towers import build_two_tower_model


def compile_model(model: tf.keras.Model, lr: float = LEARNING_RATE) -> tf.keras.Model:
    """Compile the two-tower model with optimizer and loss."""
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_class_weights(y_train: np.ndarray) -> dict:
    """Compute balanced class weights from training labels."""
    classes = np.unique(y_train).astype(int)
    weights = compute_class_weight("balanced", classes=classes, y=y_train.astype(int))
    return dict(zip(classes, weights))


def get_callbacks(model_dir: Path = DATA_MODELS) -> list:
    """Standard callbacks: checkpoint, early stopping, LR reduction."""
    model_dir.mkdir(parents=True, exist_ok=True)
    return [
        ModelCheckpoint(
            filepath=str(model_dir / "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=REDUCE_LR_FACTOR,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


def train_model(
    customer_feature_dim: int,
    product_feature_dim: int,
    X_train_customer: np.ndarray,
    X_train_product: np.ndarray,
    y_train: np.ndarray,
    X_val_customer: np.ndarray,
    X_val_product: np.ndarray,
    y_val: np.ndarray,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> tuple:
    """Full training pipeline.

    Returns:
        (model, history)
    """
    print(f"Building model: customer_dim={customer_feature_dim}, product_dim={product_feature_dim}")
    model = build_two_tower_model(customer_feature_dim, product_feature_dim)
    model = compile_model(model)
    model.summary()

    class_weights = get_class_weights(y_train)
    print(f"Class weights: {class_weights}")

    callbacks = get_callbacks()

    history = model.fit(
        [X_train_customer, X_train_product],
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=([X_val_customer, X_val_product], y_val),
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    return model, history


def load_processed_data(data_dir: Path = DATA_PROCESSED) -> dict:
    """Load all processed numpy arrays."""
    return {
        "X_train_customer": np.load(data_dir / "X_train_customer.npy"),
        "X_train_product":  np.load(data_dir / "X_train_product.npy"),
        "y_train":          np.load(data_dir / "y_train.npy"),
        "X_val_customer":   np.load(data_dir / "X_val_customer.npy"),
        "X_val_product":    np.load(data_dir / "X_val_product.npy"),
        "y_val":            np.load(data_dir / "y_val.npy"),
        "X_test_customer":  np.load(data_dir / "X_test_customer.npy"),
        "X_test_product":   np.load(data_dir / "X_test_product.npy"),
        "y_test":           np.load(data_dir / "y_test.npy"),
    }


if __name__ == "__main__":
    data = load_processed_data()
    model, history = train_model(
        customer_feature_dim=data["X_train_customer"].shape[1],
        product_feature_dim=data["X_train_product"].shape[1],
        **{k: v for k, v in data.items() if k != "X_test_customer" and k != "X_test_product" and k != "y_test"},
    )
    print("\nTraining complete.")
