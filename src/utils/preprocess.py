import re
import numpy as np
from PIL import Image


def preprocess_image(file_stream, image_size=(224, 224)):
    img = Image.open(file_stream).convert("RGB").resize(tuple(image_size))
    arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def preprocess_tabular(form_data: dict, metadata: dict, scaler):
    feature_names = metadata.get("feature_names", [])
    medians = metadata.get("imputation_medians", {})

    row = []
    for col in feature_names:
        raw_val = form_data.get(col, "")
        if raw_val == "" or raw_val is None:
            val = float(medians.get(col, 0.0))
        else:
            val = float(raw_val)
        row.append(val)

    X = np.array([row], dtype=np.float32)
    return scaler.transform(X).astype(np.float32)


def clean_tweet(text: str) -> str:
    text = re.sub(r"http\S+|www\S+|https\S+", "", str(text), flags=re.MULTILINE)
    text = re.sub(r"\@\w+|\#", "", text)
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text