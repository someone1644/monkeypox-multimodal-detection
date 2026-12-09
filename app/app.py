import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gradio as gr
import numpy as np
import tensorflow as tf

from utils.preprocessing import find_model_path, preprocess_pil

MPX_LABEL = "Monkeypox"
OTHERS_LABEL = "Others (Chickenpox/Measles)"

model = tf.keras.models.load_model(find_model_path())


def predict_monkeypox(img, has_fever, has_lymph_nodes):
    if img is None:
        return None, "Please upload an image."
    try:
        img_array = preprocess_pil(img)  # converts RGBA/grayscale to RGB
        metadata_array = np.array([[float(has_fever), float(has_lymph_nodes)]], dtype=np.float32)
        prob_others = float(model.predict(
            {"image_input": img_array, "metadata_input": metadata_array}, verbose=0
        )[0][0])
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
        """
        # Monkeypox Detection: Multi-Modal Xception Demo
        Upload a skin-lesion image and tick the symptoms. The model compares Monkeypox against
        chickenpox/measles only; any other image will still be forced into one of these two groups.
        """
    )
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Inputs")
            input_image = gr.Image(type="pil", label="Skin lesion image")
            with gr.Group():
                gr.Markdown("**Clinical symptoms**")
                fever_check = gr.Checkbox(label="Fever (>38°C / 100.4°F)")
                lymph_check = gr.Checkbox(label="Lymphadenopathy (swollen lymph nodes)")
            analyze_btn = gr.Button("Analyse", variant="primary")
            gr.ClearButton(components=[input_image, fever_check, lymph_check])
        with gr.Column(scale=1):
            gr.Markdown("### Model output")
            output_labels = gr.Label(num_top_classes=2, label="Model probabilities")
            clinical_alert = gr.Markdown("Awaiting input...")
    gr.Markdown("---")
    gr.Markdown(
        "*Academic demo only, not a medical device. The symptom inputs were trained on synthetic data "
        "derived from the class label, so ticking them strongly pushes the output; see the README.*"
    )
    analyze_btn.click(
        fn=predict_monkeypox,
        inputs=[input_image, fever_check, lymph_check],
        outputs=[output_labels, clinical_alert],
    )

if __name__ == "__main__":
    dashboard.launch()
