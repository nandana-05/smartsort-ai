import os
import json
import time
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from gtts import gTTS
from playsound import playsound

MODEL_PATH = os.path.join("model", "smartsort_model.h5")
CLASS_INDEX_PATH = os.path.join("model", "class_indices.json")
IMG_SIZE = (224, 224)
AUDIO_TEMP_PATH = "temp_description.mp3"
COOLDOWN_SECONDS = 4  # avoid speaking every single frame

# 1. LOAD MODEL + CLASS NAMES
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_INDEX_PATH, "r") as f:
    class_names = json.load(f)

print("Classes:", class_names)


# 2. GenAI-STYLE DESCRIPTION MODULE

DESCRIPTIONS = {
    "cardboard": "This is cardboard. Flatten it and place it in the paper recycling bin.",
    "glass": "This is glass. Rinse it if needed and place it in the glass recycling bin. Handle with care.",
    "metal": "This is metal. It is recyclable. Place it in the metal recycling bin.",
    "paper": "This is paper. Place it in the paper recycling bin. Avoid recycling greasy or wet paper.",
    "plastic": "This is plastic. Check the recycling code, rinse it, and place it in the plastic recycling bin.",
    "trash": "This item is classified as general trash and is not recyclable. Please dispose of it in the general waste bin.",
}


def generate_description(label: str) -> str:
    """Return a descriptive, human-friendly sentence for the detected class."""
    return DESCRIPTIONS.get(label, f"Detected item classified as {label}.")


# 3. TEXT-TO-SPEECH MODULE
def speak(text: str):
    try:
        tts = gTTS(text=text, lang="en")
        tts.save(AUDIO_TEMP_PATH)
        playsound(AUDIO_TEMP_PATH)
        os.remove(AUDIO_TEMP_PATH)
    except Exception as e:
        print("TTS error (check internet connection for gTTS):", e)


# 4. PREDICTION HELPER
def predict_frame(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_array = np.expand_dims(img, axis=0).astype("float32")
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array, verbose=0)[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx])
    label = class_names[idx]
    return label, confidence

# 5. REAL-TIME LOOP
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: could not access webcam.")
        return

    last_spoken_time = 0
    last_label = None

    print("SmartSort AI running. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        label, confidence = predict_frame(frame)

        display_text = f"{label} ({confidence*100:.1f}%)"
        cv2.putText(
            frame, display_text, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
        cv2.imshow("SmartSort AI - Waste Detection", frame)

        now = time.time()
        # Speak automatically when a new, confident classification is found
        if confidence > 0.70 and (label != last_label or now - last_spoken_time > COOLDOWN_SECONDS):
            description = generate_description(label)
            print(f"\n[Detected] {label} ({confidence*100:.1f}%) -> {description}")
            speak(description)
            last_spoken_time = now
            last_label = label

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
