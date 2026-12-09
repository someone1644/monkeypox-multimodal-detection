# Monkeypox Detection using Multi-Modal Deep Learning

## Demo
![Demo](assets/demo.png)

> **Known limitation:** the clinical metadata is synthetic and was generated using the class label, which leaks the answer into the inputs. Accuracy and recall measured with it do not reflect real diagnostic ability. This is a learning project, not a diagnostic tool.

## Overview
This project implements a multi-modal deep learning system that combines image-based features and clinical metadata to simulate real-world medical diagnosis of Monkeypox.

The model integrates a pre-trained Xception convolutional neural network with structured clinical inputs (fever and lymphadenopathy) using a late fusion architecture.

---

## Key Features
- Multi-input neural network combining image and tabular data
- Transfer learning using Xception
- Custom data pipeline for synchronized multi-modal inputs
- Interactive Gradio-based interface for real-time predictions

---

## Key Insight
Unlike traditional models that rely only on image data, this system integrates clinical symptoms with visual features.

This allows the model to illustrate diagnostic reasoning, where both visual examination and patient symptoms are considered before making a decision.

---

## Project Structure
- `app/` – Gradio application  
- `model/` – Training script  
- `evaluation/` – Evaluation and testing scripts  
- `utils/` – Shared preprocessing (`preprocessing.py`) and metadata generation  
- `data/` – Dataset folders (not tracked) and `sample_images/` (the test images)  

---

## Dataset
This project uses the public Monkeypox Skin Lesion Dataset (MSLD): 228 original images from
patients with Monkeypox or other rashes (chickenpox, measles), plus augmented copies.
The images are not in this repository except for `data/sample_images/`, which holds the 45 original
test images (20 Monkeypox, 25 Others).

1. Download MSLD and extract its `Fold1` split, which keeps patients separate across splits.
2. Arrange the images as:
   ```
   data/train/{Monkeypox,Others}/   (augmented training images)
   data/val/{Monkeypox,Others}/     (augmented validation images)
   data/test/{Monkeypox,Others}/    (original test images)
   ```
3. Generate the synthetic symptom CSVs (symptoms are drawn once per patient):
   ```bash
   python utils/generate_metadata.py
   ```
   If `data/test/` is missing, the test CSV is built from `data/sample_images/`.

---

## Model File

The trained model file is not included in this repository due to size constraints.

Download it from:
https://drive.google.com/file/d/1SPjgqz-hum-Ocm6bW4aF2z6-YIuMKiBP/view?usp=sharing

After downloading, place it in:
saved_model/model.h5

Note: the linked model was trained with an older version of `model/train.py` (different fusion head,
and a data loader that could pair images with the wrong symptom rows). Retrain with the current
script for results that match this code.

---

## Installation
```bash
pip install -r requirements.txt
```

## Running the Application
```bash
python app/app.py
```

## Quick Test
Run the application and upload sample images from:
data/sample_images/

Ensure the model file is present in:
saved_model/model.h5

## Model Training
```bash
python model/train.py
```
## Evaluation
```bash
python evaluation/evaluate.py
```
Reports test results with Monkeypox as the positive class and 95% confidence intervals, plus a
metadata ablation (real, zeroed, all-ones and shuffled symptoms) and a symptoms-only baseline,
which show how much the model relies on the leaked symptom inputs.

## Results
No performance figures are claimed. Earlier accuracy and recall numbers were affected by the label leak described above. A fair evaluation needs a model trained on images only, or clinical data collected independently of the label.

## Notes
* Clinical metadata used in this project is synthetically generated to simulate real-world diagnostic conditions.
* This project is intended for academic and research purposes only and should not be used for medical diagnosis.