"""
model/train.py
Training pipeline for Monkeypox detection with a pre-trained Xception backbone.

Variants (see `python model/train.py --help`):
- default          multi-modal: image + two synthetic symptoms, frozen Xception, 128 px  -> saved_model/model.keras
- --image-only     image only, frozen Xception                                          -> saved_model/image_only.keras
- --finetune       adds a second phase that unfreezes Xception's top blocks at a low learning rate,
                   with random augmentation during training (use with --image-size 224)

Label convention: Monkeypox = 0, Others = 1; the sigmoid output is P(Others).
The symptom values are synthetic and drawn from the class label (see README).
"""

import argparse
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
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import Xception
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from utils.preprocessing import SAVED_MODEL_DIR, load_metadata_csv, make_dataset

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

BATCH_SIZE = 32
RANDOM_SEED = 42
# Xception's last two blocks (exit flow); unfrozen in the fine-tuning phase.
FINETUNE_FROM_LAYER = "block13_sepconv1_act"


def build_model(image_size=(128, 128), use_metadata=True, augment=False, dropout_rate=0.4):
    """
    - Image branch: [augmentation] -> Xception (ImageNet, frozen) -> GAP -> Dense(128)
    - Metadata branch (optional): Dense(16) -> BatchNormalization -> Dense(8)
    - Head: [Concatenate] -> Dense(32) -> Dense(1, sigmoid)
    Returns (model, backbone).
    """
    image_input = layers.Input(shape=(*image_size, 3), name="image_input")
    x = image_input
    if augment:
        # Active only during training. Inputs are already scaled to [-1, 1].
        x = layers.RandomFlip("horizontal_and_vertical", name="aug_flip")(x)
        x = layers.RandomRotation(0.1, fill_mode="reflect", name="aug_rotate")(x)
        x = layers.RandomZoom(0.1, fill_mode="reflect", name="aug_zoom")(x)
        x = layers.RandomContrast(0.1, name="aug_contrast")(x)

    backbone = Xception(weights='imagenet', include_top=False, input_shape=(*image_size, 3))
    backbone.trainable = False
    # training=False keeps BatchNorm statistics fixed even after unfreezing.
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation='relu', name="img_dense")(x)
    x = layers.Dropout(dropout_rate, name="img_dropout")(x)

    inputs = [image_input]
    if use_metadata:
        metadata_input = layers.Input(shape=(2,), name="metadata_input")
        m = layers.Dense(16, activation='relu', name="meta_dense1")(metadata_input)
        m = layers.BatchNormalization(name="meta_bn")(m)
        m = layers.Dense(8, activation='relu', name="meta_dense2")(m)
        x = layers.Concatenate(name="multimodal_fusion")([x, m])
        inputs.append(metadata_input)

    x = layers.Dense(32, activation='relu', name="fusion_dense")(x)
    x = layers.Dropout(0.2, name="fusion_dropout")(x)
    output = layers.Dense(1, activation='sigmoid', name="output")(x)

    name = "MultiModal_Xception" if use_metadata else "ImageOnly_Xception"
    model = Model(inputs=inputs if use_metadata else image_input, outputs=output, name=name)
    return model, backbone


def unfreeze_top(backbone, from_layer=FINETUNE_FROM_LAYER):
    """Make layers from `from_layer` onward trainable, keeping every BatchNorm frozen."""
    backbone.trainable = True
    names = [l.name for l in backbone.layers]
    start = names.index(from_layer)
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= start and not isinstance(layer, layers.BatchNormalization)
    n_trainable = sum(1 for l in backbone.layers if l.trainable)
    print(f"   -> Unfroze {n_trainable} backbone layers from '{from_layer}' onward")


def balanced_class_weights(labels):
    """Weights inversely proportional to class frequency (sklearn's 'balanced' rule)."""
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=2)
    return {i: float(len(labels) / (2.0 * c)) for i, c in enumerate(counts) if c > 0}


def merge_histories(*histories):
    merged = {}
    for h in histories:
        if h is None:
            continue
        for k, v in h.history.items():
            merged.setdefault(k, []).extend(v)
    return merged


def plot_and_save_metrics(history, out_path, title, phase_boundary=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    epochs_range = range(1, len(history['accuracy']) + 1)
    for ax, key, label in [(ax1, 'accuracy', 'Accuracy'), (ax2, 'loss', 'Loss')]:
        ax.plot(epochs_range, history[key], 'b-', label=f'Train {label}', linewidth=2)
        ax.plot(epochs_range, history[f'val_{key}'], 'r--', label=f'Val {label}', linewidth=2)
        if phase_boundary:
            ax.axvline(phase_boundary + 0.5, color='gray', linestyle=':', label='Fine-tuning starts')
        ax.set_title(f'{label} ({title})', fontsize=11, fontweight='bold', pad=10)
        ax.set_xlabel('Epochs')
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[+] Saved training curves to: {out_path}")


def callbacks(patience):
    return [
        EarlyStopping(monitor='val_loss', patience=patience, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2, min_lr=1e-6, verbose=1),
    ]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image-only", action="store_true", help="train without the symptom inputs")
    p.add_argument("--finetune", action="store_true",
                   help="add a phase that unfreezes Xception's top blocks; also enables augmentation")
    p.add_argument("--image-size", type=int, default=128, help="square input size in pixels (default 128)")
    p.add_argument("--epochs", type=int, default=10, help="epochs for the frozen-backbone phase")
    p.add_argument("--finetune-epochs", type=int, default=10, help="epochs for the fine-tuning phase")
    p.add_argument("--name", default=None,
                   help="output name in saved_model/ (default: model, image_only, or image_only_finetuned)")
    return p.parse_args()


def main():
    args = parse_args()
    use_metadata = not args.image_only
    image_size = (args.image_size, args.image_size)
    name = args.name or ("model" if use_metadata and not args.finetune else
                         "_".join(filter(None, ["image_only" if not use_metadata else "multimodal",
                                                "finetuned" if args.finetune else ""])))
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    print("=" * 60)
    print(f"TRAINING: {'multi-modal' if use_metadata else 'image-only'} Xception, {args.image_size}px, "
          f"{'fine-tuned' if args.finetune else 'frozen backbone'} -> saved_model/{name}.keras")
    print("=" * 60)

    train_csv = PROJECT_ROOT / "train_metadata.csv"
    val_csv = PROJECT_ROOT / "val_metadata.csv"
    if not train_csv.exists() or not val_csv.exists():
        raise FileNotFoundError("Metadata CSVs not found. Run `python utils/generate_metadata.py` first.")

    print("1. Loading training and validation data...")
    train_df = load_metadata_csv(train_csv)
    val_df = load_metadata_csv(val_csv)
    ds_kwargs = dict(batch_size=BATCH_SIZE, image_size=image_size, image_only=not use_metadata)
    train_ds = make_dataset(train_df, shuffle=True, seed=RANDOM_SEED, **ds_kwargs)
    val_ds = make_dataset(val_df, **ds_kwargs)
    print(f"   -> Train: {len(train_df)} images {train_df['class'].value_counts().to_dict()}")
    print(f"   -> Val:   {len(val_df)} images {val_df['class'].value_counts().to_dict()}")
    class_weight = balanced_class_weights(train_df["label"])
    print(f"   -> Class weights: {class_weight}")

    print("\n2. Building model...")
    model, backbone = build_model(image_size, use_metadata=use_metadata, augment=args.finetune)
    model.compile(optimizer=Adam(learning_rate=1e-3), loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    # The validation set drives early stopping and LR decay, so its scores are
    # optimistic. Report final results from evaluation/evaluate.py on the test set.
    print("\n3. Phase 1: training the head on a frozen backbone...")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                   class_weight=class_weight, callbacks=callbacks(patience=4), verbose=2)

    h2 = None
    if args.finetune:
        print("\n4. Phase 2: fine-tuning Xception's top blocks at a low learning rate...")
        unfreeze_top(backbone)
        model.compile(optimizer=Adam(learning_rate=1e-5), loss='binary_crossentropy', metrics=['accuracy'])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.finetune_epochs,
                       class_weight=class_weight, callbacks=callbacks(patience=4), verbose=2)

    print("\n5. Saving model and plots...")
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    history = merge_histories(h1, h2)
    title = f"{'Multi-Modal' if use_metadata else 'Image-Only'} Xception{', fine-tuned' if args.finetune else ''}"
    plot_and_save_metrics(history, SAVED_MODEL_DIR / f"{name}_training_metrics.png", title,
                          phase_boundary=len(h1.history['loss']) if h2 else None)

    keras_path = SAVED_MODEL_DIR / f"{name}.keras"
    model.save(keras_path)
    print(f"[+] Saved Keras model to: {keras_path}")
    if name == "model":  # keep the legacy .h5 the README's download instructions mention
        try:
            model.save(SAVED_MODEL_DIR / "model.h5")
        except Exception as e:
            print(f"[!] H5 export skipped ({e}); model.keras is the primary file.")

    print("=" * 60)
    print(f"TRAINING COMPLETE - run `python evaluation/evaluate.py --model {name}` for test results")
    print("=" * 60)


if __name__ == "__main__":
    main()
