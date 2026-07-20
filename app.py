import os
import json
import io

import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from gtts import gTTS

MODEL_PATH = os.path.join("model", "smartsort_model.h5")
CLASS_INDEX_PATH = os.path.join("model", "class_indices.json")
IMG_SIZE = (224, 224)

# GenAI-STYLE DESCRIPTION MODULE
DESCRIPTIONS = {
    "cardboard": "This is cardboard. Flatten it and place it in the paper recycling bin.",
    "glass": "This is glass. Rinse it if needed and place it in the glass recycling bin. Handle with care.",
    "metal": "This is metal. It is recyclable. Place it in the metal recycling bin.",
    "paper": "This is paper. Place it in the paper recycling bin. Avoid recycling greasy or wet paper.",
    "plastic": "This is plastic. Check the recycling code, rinse it, and place it in the plastic recycling bin.",
    "trash": "This item is classified as general trash and is not recyclable. Please dispose of it in the general waste bin.",
}


def generate_description(label: str) -> str:
    return DESCRIPTIONS.get(label, f"Detected item classified as {label}.")


# MODEL LOADING (cached so it only loads once per session)
@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_INDEX_PATH, "r") as f:
        class_names = json.load(f)
    return model, class_names


def predict_image(model, class_names, pil_image: Image.Image):
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    img_array = np.expand_dims(np.array(img), axis=0).astype("float32")
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array, verbose=0)[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx])
    label = class_names[idx]
    return label, confidence


def text_to_speech_bytes(text: str) -> bytes:
    tts = gTTS(text=text, lang="en")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


# STREAMLIT UI
st.set_page_config(page_title="SmartSort AI", page_icon="♻️", layout="centered")

st.title("♻️ SmartSort AI")
st.write(
    "AI-powered waste segregation assistant. Upload a photo or take a snapshot, "
    "and it will classify the item and tell you how to dispose of it — with voice feedback."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found at 'model/smartsort_model.h5'. "
        "Please run 'python train_model.py' first to train and save the model."
    )
    st.stop()

model, class_names = load_model_and_classes()

st.subheader("1. Provide an image")
tab_upload, tab_camera = st.tabs(["📁 Upload Image", "📷 Use Camera"])

image_input = None

with tab_upload:
    uploaded_file = st.file_uploader("Upload an image of a waste item", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image_input = Image.open(uploaded_file)

with tab_camera:
    camera_file = st.camera_input("Take a photo")
    if camera_file is not None:
        image_input = Image.open(camera_file)

if image_input is not None:
    st.subheader("2. Result")
    st.image(image_input, caption="Input image", use_container_width=True)

    with st.spinner("Classifying..."):
        label, confidence = predict_image(model, class_names, image_input)

    if confidence < 0.55:
        st.warning(
            f"⚠️ Low confidence ({confidence*100:.1f}%) — the model isn't sure. "
            f"Best guess: **{label.upper()}**. Try a plain, non-glossy background, "
            f"fill more of the frame with the object, and avoid strong backlighting."
        )
    else:
        st.success(f"**Detected: {label.upper()}**  (confidence: {confidence*100:.1f}%)")

    description = generate_description(label)
    st.write(f"🧠 **Description:** {description}")

    with st.spinner("Generating voice feedback..."):
        audio_bytes = text_to_speech_bytes(description)

    st.audio(audio_bytes, format="audio/mp3")
else:
    st.info("Upload an image or take a snapshot above to get started.")