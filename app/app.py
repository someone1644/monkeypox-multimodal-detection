import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import numpy as np
import tensorflow as tf

from utils.preprocessing import SAVED_MODEL_DIR, find_model_path, model_spec, preprocess_pil

MPX_LABEL = "Monkeypox"
OTHERS_LABEL = "Others (Chickenpox/Measles)"
# Best model first; override with the MPX_MODEL environment variable (e.g. MPX_MODEL=model).
MODEL_PREFERENCE = ["image_only_finetuned", "image_only", "model"]


def load_model():
    names = [os.environ["MPX_MODEL"]] if os.environ.get("MPX_MODEL") else MODEL_PREFERENCE
    for name in names:
        try:
            path = find_model_path(name=name)
        except FileNotFoundError:
            continue
        return tf.keras.models.load_model(path), name
    raise FileNotFoundError(f"None of {names} found in {SAVED_MODEL_DIR}. See the README.")


model, MODEL_NAME = load_model()
IMAGE_SIZE, USES_METADATA = model_spec(model)
print(f"[app] Loaded saved_model/{MODEL_NAME} ({IMAGE_SIZE[0]}px, "
      f"{'image + symptoms' if USES_METADATA else 'image only'})")


def predict_monkeypox(img, has_fever=False, has_lymph_nodes=False):
    if img is None:
        return None, "Please upload an image."
    try:
        img_array = preprocess_pil(img, IMAGE_SIZE)  # converts RGBA/grayscale to RGB
        if USES_METADATA:
            metadata = np.array([[float(has_fever), float(has_lymph_nodes)]], dtype=np.float32)
            inputs = {"image_input": img_array, "metadata_input": metadata}
        else:
            inputs = img_array
        prob_others = float(model.predict(inputs, verbose=0)[0][0])
    except Exception as e:
        return None, f"Could not analyse this image: {e}"

    prob_mpx = 1.0 - prob_others
    results = {MPX_LABEL: prob_mpx, OTHERS_LABEL: prob_others}
    if prob_mpx >= 0.5:
        alert = ("### Model leans toward Monkeypox\n"
                 "This is not a diagnosis. Only a laboratory PCR test can confirm Monkeypox.")
    else:
        alert = ("### Model leans toward chickenpox/measles\n"
                 "This is not a diagnosis. The model only knows these two groups and cannot rule out other conditions.")
    return results, alert


with gr.Blocks() as dashboard:
    gr.Markdown(
        f"""
        # Monkeypox Detection: Xception Demo
        Upload a skin-lesion image. The model compares Monkeypox against chickenpox/measles only;
        any other image will still be forced into one of these two groups.

        Model: `{MODEL_NAME}` ({IMAGE_SIZE[0]}px, {'image + symptoms' if USES_METADATA else 'image only'})
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Inputs")
            input_image = gr.Image(type="pil", label="Skin lesion image")
            inputs = [input_image]
            if USES_METADATA:
                with gr.Group():
                    gr.Markdown("**Clinical symptoms**")
                    fever_check = gr.Checkbox(label="Fever (>38°C / 100.4°F)")
                    lymph_check = gr.Checkbox(label="Lymphadenopathy (swollen lymph nodes)")
                inputs += [fever_check, lymph_check]
            analyze_btn = gr.Button("Analyse", variant="primary")
            gr.ClearButton(components=inputs)
        with gr.Column(scale=1):
            gr.Markdown("### Model output")
            output_labels = gr.Label(num_top_classes=2, label="Model probabilities")
            clinical_alert = gr.Markdown("Awaiting input...")
    gr.Markdown("---")
    gr.Markdown(
        "*Academic demo only, not a medical device. Tested on 45 images from one dataset split; "
        "see the README for results and limitations.*"
    )
    analyze_btn.click(fn=predict_monkeypox, inputs=inputs, outputs=[output_labels, clinical_alert])

if __name__ == "__main__":
    dashboard.launch()
