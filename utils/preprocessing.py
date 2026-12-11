"""
utils/preprocessing.py
One place for the data conventions shared by training, evaluation and the app,
so the three cannot drift apart.

Label convention (kept for compatibility with existing saved models):
    Monkeypox = 0, Others = 1, and the model's sigmoid output is P(Others).
    P(Monkeypox) is therefore 1 - output.

TensorFlow is imported inside the functions that need it, so the path and CSV
helpers can be used (and tested) without loading TensorFlow.
"""

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVED_MODEL_DIR = PROJECT_ROOT / "saved_model"

IMAGE_SIZE = (128, 128)
CLASS_NAMES = ("Monkeypox", "Others")  # index == label
METADATA_COLS = ["fever", "lymph_nodes"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

_PATIENT_RE = re.compile(r"^(N?M\d+)", re.IGNORECASE)


def patient_id(path):
    """Patient ID from an MSLD filename, e.g. 'M01_02_05.jpg' -> 'M01', 'NM12_01.jpg' -> 'NM12'."""
    match = _PATIENT_RE.match(Path(str(path).replace("\\", "/")).name)
    if not match:
        raise ValueError(f"Cannot read a patient ID from filename: {path}")
    return match.group(1).upper()


def resolve_path(path, root=PROJECT_ROOT):
    """Turn a CSV path (absolute, project-relative, '../'-prefixed, or with backslashes) into an absolute path."""
    p = str(path).replace("\\", "/")
    if os.path.isabs(p):
        return p
    while p.startswith("../"):
        p = p[3:]
    return str(Path(root) / p)


def load_metadata_csv(csv_path, root=PROJECT_ROOT):
    """
    Read a metadata CSV, resolve image paths and add an integer 'label' column.
    Rows whose image file is missing are dropped with a warning, never silently.
    """
    df = pd.read_csv(csv_path)
    missing_cols = {"filename", "class", *METADATA_COLS} - set(df.columns)
    if missing_cols:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing_cols)}")

    unknown = set(df["class"]) - set(CLASS_NAMES)
    if unknown:
        raise ValueError(f"{csv_path} has unknown classes: {sorted(unknown)}")

    df["full_path"] = df["filename"].apply(lambda x: resolve_path(x, root))
    exists = df["full_path"].apply(os.path.exists)
    if not exists.all():
        n_missing = int((~exists).sum())
        example = df.loc[~exists, "full_path"].iloc[0]
        warnings.warn(f"{csv_path}: {n_missing} image(s) not found and skipped (e.g. {example})")
        df = df[exists]
    if df.empty:
        raise FileNotFoundError(f"No images listed in {csv_path} exist on disk.")

    df = df.reset_index(drop=True)
    df["label"] = df["class"].map({name: i for i, name in enumerate(CLASS_NAMES)}).astype(np.float32)
    return df


def decode_and_preprocess(path, image_size=IMAGE_SIZE):
    """Graph-mode image loader used by tf.data: any JPEG/PNG -> RGB -> bilinear resize -> Xception scaling."""
    import tensorflow as tf
    from tensorflow.keras.applications.xception import preprocess_input

    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(tf.cast(img, tf.float32), image_size, method="bilinear")
    img.set_shape((*image_size, 3))
    return preprocess_input(img)


def preprocess_pil(img, image_size=IMAGE_SIZE):
    """App-side loader matching decode_and_preprocess: PIL image -> (1, H, W, 3) model input."""
    import tensorflow as tf
    from tensorflow.keras.applications.xception import preprocess_input

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    arr = tf.image.resize(arr, image_size, method="bilinear").numpy()
    return preprocess_input(arr[np.newaxis, ...])


def make_dataset(df, batch_size=32, shuffle=False, seed=42, metadata=None,
                 image_size=IMAGE_SIZE, image_only=False):
    """
    Build a tf.data pipeline that keeps image, metadata and label of each row together.
    `metadata` overrides the CSV symptom values (used for ablations); shape (len(df), 2).
    `image_only=True` yields (image, label) for models without a metadata input.
    """
    import tensorflow as tf

    meta = df[METADATA_COLS].to_numpy(np.float32) if metadata is None else np.asarray(metadata, np.float32)
    if meta.shape != (len(df), len(METADATA_COLS)):
        raise ValueError(f"metadata must have shape {(len(df), len(METADATA_COLS))}, got {meta.shape}")

    ds = tf.data.Dataset.from_tensor_slices((df["full_path"].to_numpy(), meta, df["label"].to_numpy(np.float32)))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=seed, reshuffle_each_iteration=True)

    def to_inputs(path, m, label):
        img = decode_and_preprocess(path, image_size)
        if image_only:
            return img, label
        return {"image_input": img, "metadata_input": m}, label

    return ds.map(to_inputs, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def model_spec(model):
    """(image_size, uses_metadata) read from a loaded Keras model."""
    inputs = model.inputs if isinstance(model.inputs, (list, tuple)) else [model.inputs]
    image_input = next(t for t in inputs if len(t.shape) == 4)
    return (int(image_input.shape[1]), int(image_input.shape[2])), len(inputs) > 1


def find_model_path(saved_dir=SAVED_MODEL_DIR, name="model"):
    """Prefer the native .keras file, fall back to legacy .h5."""
    for name in (f"{name}.keras", f"{name}.h5"):
        candidate = Path(saved_dir) / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No model.keras or model.h5 in {saved_dir}. Train one with `python model/train.py` "
        "or download it as described in the README."
    )
