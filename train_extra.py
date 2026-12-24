import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


def main():
    output_dir = Path("src/models/extra")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset bawaan scikit-learn (569 sampel, 30 fitur -> ambil 8 fitur mean utama)
    dataset = load_breast_cancer()
    feature_names = [str(name) for name in dataset.feature_names[:8]]
    X = dataset.data[:, :8]
    y = dataset.target  # 0 = malignant, 1 = benign
    class_names = ["Malignant (Ganas)", "Benign (Jinak)"]

    # 2. Split stratified 80% Train / 20% Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Latih Random Forest Classifier
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    # 4. Evaluasi lengkap
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True
    )

    # Feature importance terurut
    importances = sorted(
        [
            {"feature": fname, "importance": round(float(imp), 4)}
            for fname, imp in zip(feature_names, model.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    # Ambil 6 sampel nyata dari data test (3 Malignant, 3 Benign) untuk tab Dataset & 1-click Uji Coba
    samples = []
    for target_cls in [0, 1]:
        indices = np.where(y_test == target_cls)[0][:3]
        for idx in indices:
            row_vals = [round(float(v), 4) for v in X_test[idx]]
            samples.append(
                {
                    "label": class_names[target_cls],
                    "target": int(target_cls),
                    "values": dict(zip(feature_names, row_vals)),
                }
            )

    # 5. Simpan model & metadata/metrik
    model_path = output_dir / "rf_breast_cancer.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    metrics_payload = {
        "model_name": "Random Forest Classifier (Extra Model)",
        "dataset_name": "Wisconsin Breast Cancer Diagnostic",
        "total_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_names": feature_names,
        "class_names": class_names,
        "class_counts": {
            "Malignant (Ganas)": int(np.sum(y == 0)),
            "Benign (Jinak)": int(np.sum(y == 1)),
        },
        "metrics": {
            "accuracy": round(acc * 100, 2),
            "roc_auc": round(roc_auc, 4),
            "macro_precision": round(float(report["macro avg"]["precision"]), 4),
            "macro_recall": round(float(report["macro avg"]["recall"]), 4),
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "per_class": {
                cls: {
                    "precision": round(float(report[cls]["precision"]), 4),
                    "recall": round(float(report[cls]["recall"]), 4),
                    "f1": round(float(report[cls]["f1-score"]), 4),
                    "support": int(report[cls]["support"]),
                }
                for cls in class_names
            },
            "confusion_matrix": cm,
        },
        "feature_importances": importances,
        "samples": samples,
    }

    metrics_path = output_dir / "extra_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print("=== EXTRA MODEL BERHASIL DILATIH ===")
    print(f"Model disimpan  : {model_path}")
    print(f"Metrik disimpan : {metrics_path}")
    print(f"Test Accuracy   : {metrics_payload['metrics']['accuracy']}%")
    print(f"ROC-AUC Score   : {metrics_payload['metrics']['roc_auc']}")
    print(f"Macro F1-Score  : {metrics_payload['metrics']['macro_f1']}")


if __name__ == "__main__":
    main()
    