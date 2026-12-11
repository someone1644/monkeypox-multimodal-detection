# Monkeypox Detection with Deep Learning

![Demo](assets/demo.png)

*The screenshot shows an earlier version of the app with symptom checkboxes. The current default
model works from the image alone, so the checkboxes are hidden unless you load the multi-modal model.*

> **Please read this first.** This is a student learning project, not a medical tool. It has only
> been tested on 45 images from a single public dataset, and its results say nothing about how it
> would perform on real patients.

## What this project does

The model looks at a photo of a skin lesion and estimates whether it is more likely to be
Monkeypox or one of two similar-looking rashes, chickenpox and measles. It is built on Xception,
an image model pre-trained on ImageNet, which we adapt to this task through transfer learning.
A small Gradio web app lets you upload a photo and see the model's prediction.

The project started as a *multi-modal* model: it combined the photo with two clinical symptoms,
fever and swollen lymph nodes, the way a doctor would weigh both what they see and what the
patient reports. That version is still included, but it has a serious flaw, explained below,
and the image-only model is now the main result.

## The problem with the symptom data

The dataset contains only photos. There is no real patient information. To try out the
multi-modal idea, we generated fever and lymph-node values ourselves, using rough rates from the
medical literature: Monkeypox patients were given fever 90% of the time, chickenpox and measles
patients 40% of the time, and so on.

Because those values were drawn *from the diagnosis itself*, they quietly hand the model a hint
about the answer. This is called label leakage, and it makes any accuracy measured with the
symptoms look better than it really is.

To find out how much the model actually leaned on this hint, we tested it with the symptoms
removed, shuffled and forced on, and we also trained a version that never sees symptoms at all.
The image-only version performed just as well, which shows the photos are doing the real work.
The details are in the Results section.

## Project structure

| Folder | What's inside |
| :--- | :--- |
| `app/` | The Gradio web app |
| `model/` | The training script |
| `evaluation/` | The script that measures performance on the test images |
| `utils/` | Shared image preprocessing, and the script that generates the symptom data |
| `data/` | The dataset folders (not included, see below) and `sample_images/`, the 45 test images |

## Getting the dataset

We use the public **Monkeypox Skin Lesion Dataset (MSLD)**. It has 228 original photos (102
Monkeypox and 126 chickenpox or measles) plus about 14 augmented copies of each, made by rotating,
flipping and recolouring the originals.

MSLD comes with ready-made splits called folds. We use `Fold1`, which keeps each patient in only
one of the training, validation and test sets. This matters: if photos of the same patient
appeared in both training and testing, the model could simply recognise the patient and the
results would be meaningless. For the same reason, don't train on the dataset's separate
`Augmented Images` folder, because it contains augmented copies of the test patients too.

Only the 45 test photos are included in this repository, in `data/sample_images/`. To train the
models yourself:

1. Download MSLD and extract `Fold1`.
2. Arrange the images like this:
   ```
   data/train/{Monkeypox,Others}/   augmented training images
   data/val/{Monkeypox,Others}/     augmented validation images
   data/test/{Monkeypox,Others}/    original test images
   ```
3. Generate the symptom data. Each patient gets one set of symptoms, shared by all of their photos.
   ```bash
   python utils/generate_metadata.py
   ```
   If `data/test/` is missing, the script uses `data/sample_images/` instead, since those are the
   same test images.

## Installation

```bash
pip install -r requirements.txt
```

TensorFlow is the only heavy dependency. If it won't load on Windows (for example, because Smart
App Control blocks its files), running the project inside WSL works well.

## Trained model files

The trained models are too large to keep in this repository, so you either train them yourself
(see below) or download one.

An older model is available here:
https://drive.google.com/file/d/1SPjgqz-hum-Ocm6bW4aF2z6-YIuMKiBP/view?usp=sharing

Save it as `saved_model/model.h5`. Be aware that it was trained with an earlier version of the
code, which had a bug that could pair photos with the wrong symptom values. For results that
match this README, retrain with the current scripts.

## Running the app

```bash
python app/app.py
```

The app looks in `saved_model/` and uses the best model it can find, trying the fine-tuned
image-only model first, then the basic image-only model, then the multi-modal one. The symptom
checkboxes only appear when the multi-modal model is loaded. To choose a model yourself, set the
`MPX_MODEL` environment variable:

```powershell
$env:MPX_MODEL = "model"      # PowerShell
python app/app.py
```

```bash
MPX_MODEL=model python app/app.py   # Linux, macOS, WSL
```

To try it out, upload any photo from `data/sample_images/`. These are the test images, so the
app's answers on them match the results reported below.

## Training

There are three versions of the model, all built on Xception:

```bash
# 1. Multi-modal: photo + symptoms, Xception frozen, 128 x 128 images
python model/train.py

# 2. Image only, Xception frozen, 128 x 128 images
python model/train.py --image-only

# 3. Image only, Xception fine-tuned, 224 x 224 images (the best model)
python model/train.py --image-only --finetune --image-size 224
```

"Frozen" means we keep Xception's pre-trained layers exactly as they are and only train a small
set of new layers on top. Fine-tuning goes a step further. After that first stage, we also let
Xception's last two blocks adjust to skin images, using a very small learning rate so they don't
lose what they learned from ImageNet. During fine-tuning, each training photo is also randomly
flipped, rotated, zoomed and contrast-adjusted, so the model sees slightly different versions
every time and is less able to memorise them.

Each run saves its model and a plot of its training curves into `saved_model/`. On an ordinary
laptop CPU, the frozen versions take a few minutes each and the fine-tuned version takes about
40 minutes.

## Evaluation

```bash
python evaluation/evaluate.py --model image_only_finetuned
```

Swap in `model` or `image_only` to test the other versions. The script reports how many of the
45 test photos the model gets right, together with a 95% confidence interval. With so few test
images, one photo moves the accuracy by about 2 percentage points, so the interval is a much
better guide than the headline number. For the multi-modal model it also runs the symptom tests
described above.

## Results

All three versions were trained with the current code and tested on the same 45 photos
(20 Monkeypox, 25 chickenpox or measles) that the models never saw during training.

"Monkeypox found" is how many of the 20 Monkeypox photos the model correctly flagged.
"Others cleared" is how many of the 25 other photos it correctly said were not Monkeypox.

| Model | Test accuracy (95% CI) | Monkeypox found | Others cleared |
| :--- | :--- | :--- | :--- |
| Simple rule using symptoms only, no photo | 66.7% (52.1–78.6%) | 20 of 20 | 10 of 25 |
| Multi-modal, frozen, 128 px | 88.9% (76.5–95.2%) | 20 of 20 | 20 of 25 |
| Image only, frozen, 128 px | 88.9% (76.5–95.2%) | 20 of 20 | 20 of 25 |
| **Image only, fine-tuned, 224 px** | **93.3% (82.1–97.7%)** | 19 of 20 | 23 of 25 |

We also tested the multi-modal model on the same photos with different symptom values:

| Symptom values given to the model | Test accuracy (95% CI) |
| :--- | :--- |
| The generated values | 88.9% (76.5–95.2%) |
| No symptoms at all | 91.1% (79.3–96.5%) |
| Both symptoms always present | 82.2% (68.7–90.7%) |
| Values shuffled between patients | 88.9% (76.5–95.2%) |

### What these numbers tell us

- **The symptoms don't help.** The image-only model scores exactly the same as the multi-modal
  one, and removing or shuffling the symptoms barely changes anything. When both symptoms are
  switched on, the model wrongly flags more photos as Monkeypox, which is exactly the shortcut
  the leaked data taught it. That is why we treat the image-only models as the real result.
- **Fine-tuning at a higher resolution looks better, but we can't be sure yet.** The fine-tuned
  model makes fewer false alarms (2 instead of 5) but misses one Monkeypox photo the others
  caught. Overall, 93.3% versus 88.9% is a difference of just two photos, and the confidence
  intervals overlap a lot, so this could be luck. Testing on all three MSLD folds, instead of
  only Fold1, would give a clearer answer.
- **The larger images and the augmentation probably made the difference, more than fine-tuning
  itself.** On the validation set, the fine-tuning stage did not improve on the frozen stage
  before it. What did change is overfitting: the frozen models reached 99–100% accuracy on
  their training photos, a sign of memorisation, while the fine-tuned model finished around 95%.
- **The validation set is too small to lean on.** It covers only 18 patients, so it gives a noisy
  signal for deciding when to stop training, and its accuracy (75–80%) doesn't line up well with
  the test results.

## Limitations

- The models have only been tested on 45 photos from one dataset. There is no evidence that they
  would work on photos taken in a clinic, on other skin tones or lighting conditions, or on
  other skin diseases.
- The model only knows two groups: Monkeypox, and chickenpox or measles. Any other photo,
  whether a different rash, healthy skin or something unrelated, will still be forced into
  one of these two groups.
- The symptom data is made up and leaks the answer, as explained above.
- This project is for learning and academic purposes only and must not be used to diagnose
  anyone. Only a laboratory test, such as PCR, can confirm Monkeypox.
