"""
utils/generate_metadata.py
Generates reproducible synthetic clinical metadata CSVs:
- train_metadata.csv      (data/train/)
- val_metadata.csv        (data/val/)
- data/test_metadata.csv  (data/test/, or data/sample_images/ if data/test/ is absent;
                           the sample images are the original MSLD test images)

KNOWN LIMITATION: symptoms are drawn from class-conditional priors, so they leak the label.
Assumed priors:
- Monkeypox: 90% fever, 80% lymphadenopathy
- Others (chickenpox / measles): 40% fever, 10% lymphadenopathy

Symptoms are drawn once per patient (e.g. M01), so every photo and augmented copy of the
same patient carries the same symptoms.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from utils.preprocessing import CLASS_NAMES, IMAGE_EXTENSIONS, patient_id

DATA_DIR = PROJECT_ROOT / "data"
RANDOM_SEED = 42

# P(symptom present | class)
PRIORS = {
    "Monkeypox": {"fever": 0.90, "lymph_nodes": 0.80},
    "Others": {"fever": 0.40, "lymph_nodes": 0.10},
}


def split_dirs():
    test_root = DATA_DIR / "test" if (DATA_DIR / "test").exists() else DATA_DIR / "sample_images"
    return {
        "train": (DATA_DIR / "train", PROJECT_ROOT / "train_metadata.csv"),
        "val": (DATA_DIR / "val", PROJECT_ROOT / "val_metadata.csv"),
        "test": (test_root, DATA_DIR / "test_metadata.csv"),
    }


def list_images(split_root):
    """(path, class) pairs for every image under split_root/<class>/, sorted for reproducibility."""
    items = []
    for class_name in CLASS_NAMES:
        folder = split_root / class_name
        if not folder.exists():
            print(f"Warning: directory not found: {folder}")
            continue
        files = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
        print(f"[+] {class_name}: {len(files)} images in {folder.relative_to(PROJECT_ROOT)}")
        items.extend((f, class_name) for f in files)
    return items


def draw_patient_symptoms(patients, rng):
    """patients: {patient_id: class}. Returns {patient_id: (fever, lymph)} drawn in sorted ID order."""
    symptoms = {}
    for pid in sorted(patients):
        prior = PRIORS[patients[pid]]
        symptoms[pid] = (int(rng.random() < prior["fever"]), int(rng.random() < prior["lymph_nodes"]))
    return symptoms


def generate_metadata_csvs():
    splits = {name: (root, out, list_images(root)) for name, (root, out) in split_dirs().items()}

    # One class per patient, and no patient in more than one split.
    patients, seen_in = {}, {}
    for split_name, (_, _, items) in splits.items():
        for path, class_name in items:
            pid = patient_id(path)
            if patients.setdefault(pid, class_name) != class_name:
                raise ValueError(f"Patient {pid} appears under both classes.")
            if seen_in.setdefault(pid, split_name) != split_name:
                raise ValueError(f"Patient {pid} appears in both {seen_in[pid]} and {split_name} (leakage).")

    symptoms = draw_patient_symptoms(patients, np.random.default_rng(RANDOM_SEED))

    for split_name, (_, output_csv, items) in splits.items():
        records = [
            {
                "filename": path.relative_to(PROJECT_ROOT).as_posix(),
                "class": class_name,
                "fever": symptoms[patient_id(path)][0],
                "lymph_nodes": symptoms[patient_id(path)][1],
            }
            for path, class_name in items
        ]
        df = pd.DataFrame(records, columns=["filename", "class", "fever", "lymph_nodes"])
        df.to_csv(output_csv, index=False)
        n_patients = df["filename"].map(patient_id).nunique() if len(df) else 0
        print(f"--> {split_name}: {output_csv.relative_to(PROJECT_ROOT)} "
              f"({len(df)} images, {n_patients} patients)\n")


if __name__ == "__main__":
    generate_metadata_csvs()
