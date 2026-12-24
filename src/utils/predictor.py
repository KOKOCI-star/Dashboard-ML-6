import numpy as np
import tensorflow as tf
from utils.loader import registry
from utils.preprocess import clean_tweet, preprocess_image, preprocess_tabular


def predict_image(file_stream):
    if registry.image_model is None:
        return {"error": "Model ResNet101 belum termuat."}

    img_size = registry.image_config.get("image_size", [224, 224])
    threshold = float(registry.image_config.get("threshold", 0.5))
    classes = registry.image_classes or ["Class 0", "Class 1"]

    X = preprocess_image(file_stream, image_size=img_size)
    prob_pos = float(registry.image_model.predict(X, verbose=0)[0][0])
    prob_neg = 1.0 - prob_pos

    pred_idx = 1 if prob_pos > threshold else 0
    confidence = (prob_pos if pred_idx == 1 else prob_neg) * 100

    return {
        "label": classes[pred_idx],
        "confidence": round(confidence, 2),
        "probabilities": {
            classes[0]: round(prob_neg * 100, 2),
            classes[1]: round(prob_pos * 100, 2),
        },
    }


def predict_tabular(form_data: dict):
    if registry.tabnet_model is None:
        return {"error": "Model TabNet belum termuat."}

    X = preprocess_tabular(form_data, registry.tabular_metadata, registry.tabular_scaler)
    probs = registry.tabnet_model.predict_proba(X)[0]
    pred_idx = int(np.argmax(probs))

    classes = registry.tabular_metadata.get(
        "class_names", registry.tabular_encoder.classes_.astype(str).tolist()
    )
    return {
        "label": classes[pred_idx],
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "probabilities": {
            cls: round(float(p) * 100, 2) for cls, p in zip(classes, probs)
        },
    }


def predict_text(raw_text: str):
    if registry.bert_model is None or registry.bert_tokenizer is None:
        return {"error": "Model BERT belum termuat."}

    cleaned = clean_tweet(raw_text)
    max_length = int(registry.text_config.get("max_length", 50))
    labels = registry.text_config.get("labels", ["Label 0", "Label 1"])

    enc = registry.bert_tokenizer(
        [cleaned],
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="tf",
    )
    outputs = registry.bert_model(enc, training=False)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs
    probs = tf.nn.softmax(logits, axis=1).numpy()[0]
    pred_idx = int(np.argmax(probs))

    return {
        "label": labels[pred_idx],
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "cleaned_text": cleaned,
        "probabilities": {
            lbl: round(float(p) * 100, 2) for lbl, p in zip(labels, probs)
        },
    }
def predict_extra(bundle, form_data):
    if bundle is None:
        raise RuntimeError("Extra model belum tersedia. Jalankan train_extra.py dulu.")

    model = bundle["model"]
    meta = bundle["meta"]
    feature_names = meta["feature_names"]
    class_names = meta["class_names"]

    values = []
    for fname in feature_names:
        raw_val = form_data.get(fname, "").strip()
        if raw_val == "":
            raise ValueError(f"Nilai fitur '{fname}' wajib diisi.")
        values.append(float(raw_val))

    arr = np.array([values], dtype=np.float64)
    probs = model.predict_proba(arr)[0]
    pred_idx = int(np.argmax(probs))

    return {
        "label": class_names[pred_idx],
        "target": pred_idx,
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "probabilities": [
            {"label": class_names[i], "prob": round(float(probs[i]) * 100, 2)}
            for i in range(len(class_names))
        ],
    }