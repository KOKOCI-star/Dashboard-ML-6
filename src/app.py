import base64
from io import BytesIO
from flask import Flask, render_template, request
from utils.loader import registry
from utils.predictor import predict_extra, predict_image, predict_tabular, predict_text

app = Flask(__name__)

registry.load_all()


@app.route("/")
def index():
    status = {
        "image": registry.image_model is not None,
        "tabular": registry.tabnet_model is not None,
        "text": registry.bert_model is not None,
        "image_classes": registry.image_classes,
        "tabular_classes": registry.tabular_metadata.get("class_names", []),
        "tabular_features_count": len(registry.tabular_metadata.get("feature_names", [])),
        "text_labels": registry.text_config.get("labels", []),
    }
    return render_template("index.html", active_page="home", status=status)


@app.route("/image", methods=["GET", "POST"])
def image_page():
    result = None
    image_b64 = None
    if request.method == "POST":
        file = request.files.get("image_file")
        if file and file.filename:
            raw_bytes = file.read()
            mime = file.mimetype or "image/jpeg"
            image_b64 = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('utf-8')}"
            result = predict_image(BytesIO(raw_bytes))
        else:
            result = {"error": "Pilih file gambar terlebih dahulu."}
    return render_template(
        "image.html", active_page="image", result=result, image_b64=image_b64
    )


@app.route("/tabular", methods=["GET", "POST"])
def tabular_page():
    feature_names = registry.tabular_metadata.get("feature_names", [])
    medians = registry.tabular_metadata.get("imputation_medians", {})
    form_values = {col: round(float(medians.get(col, 0.0)), 4) for col in feature_names}
    result = None

    if request.method == "POST":
        try:
            form_values = {col: request.form.get(col, "") for col in feature_names}
            result = predict_tabular(form_values)
        except ValueError:
            result = {"error": "Pastikan semua kolom berisi angka yang valid."}

    return render_template(
        "tabular.html",
        active_page="tabular",
        feature_names=feature_names,
        form_values=form_values,
        result=result,
    )


@app.route("/text", methods=["GET", "POST"])
def text_page():
    result = None
    user_text = ""
    if request.method == "POST":
        user_text = request.form.get("input_text", "")
        if user_text.strip():
            result = predict_text(user_text)
        else:
            result = {"error": "Masukkan teks terlebih dahulu."}
    return render_template(
        "text.html", active_page="text", result=result, user_text=user_text
    )


@app.route("/extra", methods=["GET", "POST"])
def extra_page():
    bundle = (
        {"model": registry.extra_model, "meta": registry.extra_metadata}
        if registry.extra_model is not None
        else None
    )
    meta = bundle["meta"] if bundle else None
    result = None
    error = None
    form_values = {}

    if request.method == "POST":
        form_values = request.form.to_dict()
        try:
            result = predict_extra(bundle, form_values)
        except Exception as exc:
            error = str(exc)

    return render_template(
        "extra.html",
        active_page="extra",
        meta=meta,
        result=result,
        error=error,
        form_values=form_values,
    )


if __name__ == "__main__":
    app.run(debug=True)