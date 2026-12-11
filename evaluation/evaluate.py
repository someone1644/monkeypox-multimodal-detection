"""
evaluation/evaluate.py
Evaluates the trained multi-modal model on the held-out test set (data/test_metadata.csv).

Reports, with Monkeypox treated as the positive class:
1. Classification report, accuracy and Monkeypox sensitivity/specificity with 95% Wilson intervals
2. A metadata ablation: the same images scored with the real, zeroed, all-ones and shuffled
   symptom values. A large swing shows how much the model leans on the (synthetic, label-derived)
   symptoms rather than the image.
3. A symptoms-only baseline rule, for comparison
4. Confusion matrix image in saved_model/test_confusion_matrix.png
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from utils.preprocessing import (
    CLASS_NAMES, METADATA_COLS, SAVED_MODEL_DIR, find_model_path, load_metadata_csv, make_dataset,
    model_spec,
)

plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

TEST_CSV = PROJECT_ROOT / "data" / "test_metadata.csv"
BATCH_SIZE = 32
RANDOM_SEED = 42
MONKEYPOX, OTHERS = 0, 1


def wilson_interval(successes, n, z=1.96):
    """95% Wilson score interval for a proportion; robust for small n."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(y_true, y_pred):
    """Accuracy, Monkeypox sensitivity and specificity, each with a Wilson interval."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    is_mpx = y_true == MONKEYPOX
    stats = {
        "accuracy": (int((y_true == y_pred).sum()), len(y_true)),
        "mpx_sensitivity": (int((y_pred[is_mpx] == MONKEYPOX).sum()), int(is_mpx.sum())),
        "mpx_specificity": (int((y_pred[~is_mpx] == OTHERS).sum()), int((~is_mpx).sum())),
    }
    return {k: (k_ / n if n else float("nan"), *wilson_interval(k_, n), k_, n) for k, (k_, n) in stats.items()}


def format_summary(summary):
    return "\n".join(
        f"   {name:<16} {value:6.1%}  (95% CI {lo:5.1%}-{hi:5.1%}, {k}/{n})"
        for name, (value, lo, hi, k, n) in summary.items()
    )


def predict(model, df, metadata=None):
    """Return predicted labels (0=Monkeypox, 1=Others) in the same row order as df."""
    image_size, uses_metadata = model_spec(model)
    ds = make_dataset(df, batch_size=BATCH_SIZE, metadata=metadata,
                      image_size=image_size, image_only=not uses_metadata)
    prob_others = model.predict(ds, verbose=0).ravel()
    return (prob_others >= 0.5).astype(int)


def save_confusion_matrix(y_true, y_pred, name, title):
    cm = confusion_matrix(y_true, y_pred, labels=[MONKEYPOX, OTHERS])
    fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
    ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(f'Test Set Confusion Matrix - {title}', fontsize=12, fontweight='bold', pad=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14, fontweight='bold',
                    color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    SAVED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = SAVED_MODEL_DIR / f"{name}_test_confusion_matrix.png"
    plt.savefig(out)
    plt.close(fig)
    print(f"[+] Saved confusion matrix to: {out}")


def run_ablation(model, test_df, y_true):
    """Score the same images with real, zeroed, all-ones and shuffled symptom inputs."""
    print("\n4. Metadata ablation (same images, different symptom inputs):")
    real = test_df[METADATA_COLS].to_numpy(np.float32)
    rng = np.random.default_rng(RANDOM_SEED)
    variants = {
        "real symptoms": real,
        "no symptoms (0,0)": np.zeros_like(real),
        "both symptoms (1,1)": np.ones_like(real),
        "shuffled symptoms": real[rng.permutation(len(real))],
    }
    for label, meta in variants.items():
        acc = summarize(y_true, predict(model, test_df, metadata=meta))["accuracy"]
        print(f"   {label:<20} accuracy {acc[0]:6.1%}  (95% CI {acc[1]:5.1%}-{acc[2]:5.1%})")


def run_test_evaluation(name="model"):
    print("=" * 60)
    print(f"EVALUATION ON TEST SET: saved_model/{name}")
    print("=" * 60)

    if not TEST_CSV.exists():
        raise FileNotFoundError(f"{TEST_CSV} not found. Run `python utils/generate_metadata.py` first.")
    test_df = load_metadata_csv(TEST_CSV)
    y_true = test_df["label"].to_numpy(int)
    print(f"1. Test set: {len(test_df)} images {test_df['class'].value_counts().to_dict()}")
    if len(test_df) < 100:
        print("   [!] Small test set: one image moves accuracy by "
              f"{100 / len(test_df):.1f} points. Read the confidence intervals, not the point estimates.")

    model_path = find_model_path(name=name)
    print(f"\n2. Loading model: {model_path.name}")
    model = tf.keras.models.load_model(model_path)
    image_size, uses_metadata = model_spec(model)
    title = f"{'Multi-Modal' if uses_metadata else 'Image-Only'} Xception ({image_size[0]}px)"
    print(f"   -> {title}")

    print("\n3. Scoring the test set" + (" with the real symptom values..." if uses_metadata else "..."))
    y_pred = predict(model, test_df)
    print(classification_report(y_true, y_pred, labels=[MONKEYPOX, OTHERS],
                                target_names=list(CLASS_NAMES), zero_division=0))
    print(format_summary(summarize(y_true, y_pred)))
    save_confusion_matrix(y_true, y_pred, name, title)

    if uses_metadata:
        run_ablation(model, test_df, y_true)
    else:
        print("\n4. Metadata ablation skipped: this model takes no symptom inputs.")

    print("\n5. Symptoms-only baseline (fever OR lymph nodes => Monkeypox, no image):")
    rule = np.where((test_df["fever"] + test_df["lymph_nodes"]) >= 1, MONKEYPOX, OTHERS)
    print(format_summary(summarize(y_true, rule)))
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved model on the test set.")
    parser.add_argument("--model", default="model",
                        help="model name in saved_model/, e.g. model, image_only, image_only_finetuned")
    run_test_evaluation(parser.parse_args().model)
