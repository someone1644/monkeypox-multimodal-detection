"""
model/train.py
Multi-modal training pipeline for Monkeypox detection:
1. Pre-trained Xception CNN for visual features
2. Small projection head for the two clinical symptoms (fever, lymphadenopathy)
3. Late fusion classifier

Label convention: Monkeypox = 0, Others = 1; the sigmoid output is P(Others).
Note: the symptom values are synthetic and drawn from the class label (see README),
so validation accuracy here overstates real diagnostic ability.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras.layers import (
    Input, Dense, Dropout, GlobalAveragePooling2D, Concatenate, BatchNormalization
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import Xception
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from utils.preprocessing import IMAGE_SIZE, SAVED_MODEL_DIR, load_metadata_csv, make_dataset

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

BATCH_SIZE = 32
EPOCHS = 10
RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)


def build_enhanced_multimodal_model(image_size=(128, 128, 3), dropout_rate=0.4):
    """
    - Image branch: Xception (ImageNet, frozen) -> GAP -> Dense(128)
    - Metadata branch: Dense(16) -> BatchNormalization -> Dense(8)
    - Late fusion: Concatenate -> Dense(32) -> Dense(1, sigmoid)
    """
    image_input = Input(shape=image_size, name="image_input")
    base_model = Xception(weights='imagenet', include_top=False, input_shape=image_size)
    base_model.trainable = False

    x = base_model(image_input, training=False)
    x = GlobalAveragePooling2D(name="gap")(x)
    x = Dense(128, activation='relu', name="img_dense")(x)
    x = Dropout(dropout_rate, name="img_dropout")(x)

    metadata_input = Input(shape=(2,), name="metadata_input")
    m = Dense(16, activation='relu', name="meta_dense1")(metadata_input)
    m = BatchNormalization(name="meta_bn")(m)
    m = Dense(8, activation='relu', name="meta_dense2")(m)

    combined = Concatenate(name="multimodal_fusion")([x, m])
    combined = Dense(32, activation='relu', name="fusion_dense")(combined)
    combined = Dropout(0.2, name="fusion_dropout")(combined)
    output = Dense(1, activation='sigmoid', name="output")(combined)

    model = Model(inputs=[image_input, metadata_input], outputs=output, name="Enhanced_MultiModal_Xception")
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def balanced_class_weights(labels):
    """Weights inversely proportional to class frequency (sklearn's 'balanced' rule)."""
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=2)
    return {i: len(labels) / (2.0 * c) for i, c in enumerate(counts) if c > 0}


def plot_and_save_metrics(history, save_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    epochs_range = range(1, len(history.history['accuracy']) + 1)

    ax1.plot(epochs_range, history.history['accuracy'], 'b-', label='Train Accuracy', linewidth=2)
    ax1.plot(epochs_range, history.history['val_accuracy'], 'r--', label='Val Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy (Multi-Modal Xception)', fontsize=11, fontweight='bold', pad=10)
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy')
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax2.plot(epochs_range, history.history['loss'], 'b-', label='Train Loss', linewidth=2)
    ax2.plot(epochs_range, history.history['val_loss'], 'r--', label='Val Loss', linewidth=2)
    ax2.set_title('Model Loss (Binary Cross-Entropy)', fontsize=11, fontweight='bold', pad=10)
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    out = save_dir / "training_metrics.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"[+] Saved training curves to: {out}")


def main():
    print("=" * 60)
    print("TRAINING MULTI-MODAL XCEPTION MODEL")
    print("=" * 60)

    train_csv = PROJECT_ROOT / "train_metadata.csv"
    val_csv = PROJECT_ROOT / "val_metadata.csv"
    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError("Metadata CSVs not found. Run `python utils/generate_metadata.py` first.")

    print("1. Loading training and validation data...")
    train_df = load_metadata_csv(train_csv)
    val_df = load_metadata_csv(val_csv)
    train_ds = make_dataset(train_df, batch_size=BATCH_SIZE, shuffle=True, seed=RANDOM_SEED)
    val_ds = make_dataset(val_df, batch_size=BATCH_SIZE)
    print(f"   -> Train: {len(train_df)} images {train_df['class'].value_counts().to_dict()}")
    print(f"   -> Val:   {len(val_df)} images {val_df['class'].value_counts().to_dict()}")

    class_weight = balanced_class_weights(train_df["label"])
    print(f"   -> Class weights: {class_weight}")

    print("\n2. Building model...")
    model = build_enhanced_multimodal_model(image_size=(*IMAGE_SIZE, 3))
    model.summary()

    # The validation set drives early stopping and LR decay, so its scores are
    # optimistic. Report final results from evaluation/evaluate.py on the test set.
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-5, verbose=1),
    ]

    print("\n3. Training...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    print("\n4. Saving model and plots...")
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    plot_and_save_metrics(history, SAVED_MODEL_DIR)

    keras_path = SAVED_MODEL_DIR / "model.keras"
    model.save(keras_path)
    print(f"[+] Saved Keras model to: {keras_path}")

    h5_path = SAVED_MODEL_DIR / "model.h5"
    try:
        model.save(h5_path)
        print(f"[+] Saved H5 model to: {h5_path}")
    except Exception as e:
        print(f"[!] H5 export skipped ({e}); model.keras is the primary file.")

    print("=" * 60)
    print("TRAINING COMPLETE - run `python evaluation/evaluate.py` for test results")
    print("=" * 60)


if __name__ == "__main__":
    main()
