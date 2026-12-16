import base64
import io
import os
import time

from flask import Flask, render_template, request
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge

from inference import Detector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB
detector = Detector()


def page(status=200, **context):
    return render_template("index.html", **context), status


@app.get("/")
def home():
    return page()


@app.post("/predict")
def predict():
    file = request.files.get("image")
    if not file or not file.filename:
        return page(400, error="Choose an image first.")
    data = file.read()
    try:
        image = Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"])
        image.load()  # fails here if the file is damaged
    except Exception:
        return page(400, error="That file could not be read. Upload a JPG, PNG or WEBP image.")

    start = time.perf_counter()
    scores = detector.predict(image)
    elapsed = (time.perf_counter() - start) * 1000

    label = max(scores, key=scores.get)
    preview = f"data:{Image.MIME[image.format]};base64,{base64.b64encode(data).decode()}"
    return page(label=label, confidence=scores[label], scores=scores,
                elapsed=elapsed, preview=preview, filename=file.filename)


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return page(413, error="That file is over 10 MB. Upload a smaller image.")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False)
