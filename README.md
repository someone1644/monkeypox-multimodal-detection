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
The app loads the best model it finds in `saved_model/`, in this order: `image_only_finetuned`,
`image_only`, then `model` (multi-modal). The symptom checkboxes appear only for the multi-modal
model. To choose a model explicitly, set `MPX_MODEL`, e.g. `MPX_MODEL=model python app/app.py`.

## Quick Test
Run the application and upload sample images from `data/sample_images/`. These are the test images,
so the app's accuracy on them matches the Results table below.

## Model Training
```bash
python model/train.py                                          # multi-modal, frozen Xception, 128 px -> saved_model/model.keras
python model/train.py --image-only                             # image only, frozen Xception, 128 px -> saved_model/image_only.keras
python model/train.py --image-only --finetune --image-size 224 # image only, fine-tuned, 224 px     -> saved_model/image_only_finetuned.keras
```
`--finetune` first trains the head on a frozen backbone, then unfreezes Xception's last two blocks
(BatchNorm layers stay frozen) at a learning rate of 1e-5, with random flips, rotation, zoom and
contrast applied during training. On a CPU the fine-tuned run takes about 40 minutes.

## Evaluation
```bash
python evaluation/evaluate.py --model model                 # or image_only, image_only_finetuned
```
Reports test results with Monkeypox as the positive class and 95% confidence intervals. For the
multi-modal model it also runs a metadata ablation (real, zeroed, all-ones and shuffled symptoms).
A symptoms-only baseline is printed for comparison.

## Results
All models were trained with the current code and evaluated on the 45 held-out original test images
(20 Monkeypox, 25 Others) of MSLD Fold1. Monkeypox is the positive class.

| Model | Test accuracy (95% CI) | Monkeypox sensitivity | Specificity |
| :--- | :--- | :--- | :--- |
| Symptoms-only rule, no image | 66.7% (52.1–78.6%) | 20/20 | 10/25 |
| Multi-modal, frozen Xception, 128 px | 88.9% (76.5–95.2%) | 20/20 | 20/25 |
| Image only, frozen Xception, 128 px | 88.9% (76.5–95.2%) | 20/20 | 20/25 |
| **Image only, fine-tuned Xception, 224 px** | **93.3% (82.1–97.7%)** | 19/20 | 23/25 |

Metadata ablation for the multi-modal model (same images, different symptom inputs):

| Inputs at test time | Accuracy (95% CI) |
| :--- | :--- |
| Real (synthetic) symptoms | 88.9% (76.5–95.2%) |
| Symptoms set to 0 | 91.1% (79.3–96.5%) |
| Symptoms set to 1 | 82.2% (68.7–90.7%) |
| Symptoms shuffled | 88.9% (76.5–95.2%) |

How to read this:
- The symptoms add nothing on the test set: the image-only model matches the multi-modal one, and
  zeroing or shuffling the symptoms barely changes accuracy. Setting both to 1 adds false Monkeypox
  calls, the direction the leaked training data taught. The image-only models are the honest result.
- Training at 224 px with augmentation reduced overfitting (final training accuracy about 95% instead
  of 100%). On validation, the fine-tuning phase itself did not improve on the frozen phase, so most
  of the gain likely comes from the larger input and the augmentation.
- The test set is small: 93.3% vs 88.9% is two images, and the confidence intervals overlap, so the
  improvement is not statistically established. Evaluating on all three MSLD folds would settle it.
- Validation has only 18 patients, so early stopping is noisy and validation accuracy (75–80%) is
  a poor guide to test accuracy.
- These are results on one patient-independent split, not evidence of clinical performance.

## Notes
* Clinical metadata used in this project is synthetically generated to simulate real-world diagnostic conditions.
* This project is intended for academic and research purposes only and should not be used for medical diagnosis.
