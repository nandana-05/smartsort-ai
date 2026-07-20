# SmartSort AI — Setup & Run Guide

## Folder structure expected

```
smart_waste_segregation/
├── dataset/
│   └── Garbage classification/
│       └── Garbage classification/   (or wherever your class folders sit)
│           ├── cardboard/
│           ├── glass/
│           ├── metal/
│           ├── paper/
│           ├── plastic/
│           └── trash/
├── model/                     <- created automatically after training
├── train_model.py
├── app.py
├── detect_and_speak_optional.py
└── requirements.txt
```

## Step 1 — Confirm dataset path

Open the `Garbage classification` folder on your machine and check how many
levels deep the class folders (cardboard, glass, etc.) are nested. Open
`train_model.py` and make sure `DATASET_DIR` matches that exact path.

## Step 2 — Create virtual environment (VS Code terminal)

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

## Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

## Step 4 — Train the model

```bash
python train_model.py
```

This creates:
- `model/smartsort_model.h5`
- `model/class_indices.json`

Takes ~5-10 minutes on CPU (8 epochs).

## Step 5 — Run the Streamlit app

```bash
streamlit run app.py
```

This opens a browser tab (usually `http://localhost:8501`). You can:
- Upload a photo of waste, OR
- Use the **Use Camera** tab to snap a picture with your webcam

The app will show the predicted class, a description, and play back
generated speech.

## Optional: Command-line real-time webcam version

`detect_and_speak_optional.py` runs a live OpenCV window instead of a web
app (continuous detection, not single-photo). Run with:

```bash
python detect_and_speak_optional.py
```

Press `q` to quit.

## Notes

- `gTTS` requires an internet connection (it calls Google's TTS service).
- To make the "GenAI description" module a true generative AI call instead
  of the built-in dictionary, replace `generate_description()` in `app.py`
  with an API call to Anthropic/OpenAI, prompting for a short recycling
  description of the detected label.
