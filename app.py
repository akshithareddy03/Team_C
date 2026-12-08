
import io
from pathlib import Path

import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image, ImageOps, UnidentifiedImageError


app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024

MODEL_PATH = Path(__file__).resolve().parent / "resnet50_deepfake_best.keras"

print("Loading trained deepfake detection model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "success",
        "message": "Deepfake detection backend is running"
    })


@app.route("/api/analyze-image", methods=["POST"])
def analyze_image():

    if "image" not in request.files:
        return jsonify({
            "error": "No image uploaded"
        }), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:
        return jsonify({
            "error": "No image selected"
        }), 400

    try:
        image = Image.open(
            io.BytesIO(uploaded_file.read())
        )

        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image = image.resize((224, 224))

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # The saved model already contains ResNet50 preprocessing.
        prediction = float(
            model.predict(image_array, verbose=0)[0][0]
        )

        prediction = max(0.0, min(1.0, prediction))

        # Class mapping: 0 = Fake, 1 = Real
        if prediction >= 0.5:
            classification = "REAL"
            confidence = prediction * 100
            explanation = (
                "The model predicts that this image is likely genuine."
            )
        else:
            classification = "FAKE"
            confidence = (1.0 - prediction) * 100
            explanation = (
                "The model predicts that this image may be manipulated or fake."
            )

        language = request.form.get("language", "en")

        return jsonify({
            "classification": classification,
            "confidence": round(confidence, 2),
            "explanation": explanation,
            "explanations": {
                language: explanation
            }
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({
            "error": "Invalid or unsupported image file"
        }), 400

    except Exception as error:
        app.logger.exception("Image analysis failed")
        return jsonify({
            "error": "Image analysis failed"
        }), 500


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "error": "Image file is too large. Maximum size is 15 MB."
    }), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
