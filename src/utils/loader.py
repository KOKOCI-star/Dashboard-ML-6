import os
import pickle

os.environ["TF_USE_LEGACY_KERAS"] = "1"

import json
from pathlib import Path
import joblib
import keras
from keras.applications.resnet import preprocess_input as resnet_preprocess_input
from pytorch_tabnet.tab_model import TabNetClassifier
from transformers import BertTokenizerFast, TFAutoModelForSequenceClassification

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


class ModelRegistry:
    """Memuat seluruh model & konfigurasi sekali saat server start."""

    def __init__(self):
        self.image_model = None
        self.image_classes = []
        self.image_config = {}

        self.tabnet_model = None
        self.tabular_scaler = None
        self.tabular_encoder = None
        self.tabular_metadata = {}

        self.bert_model = None
        self.bert_tokenizer = None
        self.text_config = {}

        self.extra_model = None
        self.extra_metadata = {}

    def load_all(self):
        self._load_image()
        self._load_tabular()
        self._load_text()
        self._load_extra()
        return self

    def _load_image(self):
        img_dir = MODELS_DIR / "image"
        model_path = img_dir / "resnet101_image_classifier.keras"
        if model_path.exists():
            self.image_model = keras.models.load_model(
                model_path,
                safe_mode=False,
                custom_objects={"preprocess_input": resnet_preprocess_input},
            )
            self.image_classes = json.loads((img_dir / "class_names.json").read_text(encoding="utf-8"))
            self.image_config = json.loads((img_dir / "image_config.json").read_text(encoding="utf-8"))

    def _load_tabular(self):
        tab_dir = MODELS_DIR / "tabular"
        zip_path = tab_dir / "tabnet_classifier.zip"
        if zip_path.exists():
            clf = TabNetClassifier()
            clf.load_model(str(zip_path))
            self.tabnet_model = clf
            self.tabular_scaler = joblib.load(tab_dir / "scaler.pkl")
            self.tabular_encoder = joblib.load(tab_dir / "label_encoder.pkl")
            self.tabular_metadata = json.loads((tab_dir / "metadata.json").read_text(encoding="utf-8"))

    def _load_text(self):
        txt_dir = MODELS_DIR / "text"
        bert_dir = txt_dir / "bert_model"
        tok_dir = txt_dir / "tokenizer"
        if bert_dir.exists() and tok_dir.exists():
            self.bert_tokenizer = BertTokenizerFast.from_pretrained(str(tok_dir))
            self.bert_model = TFAutoModelForSequenceClassification.from_pretrained(str(bert_dir))
            self.text_config = json.loads((txt_dir / "text_config.json").read_text(encoding="utf-8"))

    def _load_extra(self):
        bundle = load_extra_model()
        if bundle is not None:
            self.extra_model = bundle["model"]
            self.extra_metadata = bundle["meta"]


registry = ModelRegistry()

def load_extra_model():
    extra_dir = MODELS_DIR / "extra"
    model_path = extra_dir / "rf_breast_cancer.pkl"
    metrics_path = extra_dir / "extra_metrics.json"

    if not model_path.exists() or not metrics_path.exists():
        print("[WARN] Extra model belum ditemukan. Jalankan train_extra.py terlebih dahulu.")
        return None

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    with open(metrics_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    print("[OK] Extra Model (Random Forest - Breast Cancer) berhasil dimuat.")
    return {"model": model, "meta": meta}