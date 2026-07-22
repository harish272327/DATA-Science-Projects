import os
import uuid

import numpy as np
from flask import Flask, render_template, request, url_for
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

from video_utils import analyze_video
from speech_utils import video_to_transcript
from report_utils import build_report

app = Flask(__name__)

# ---------------- Configuration ----------------

UPLOAD_FOLDER = os.path.join("static", "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Reject anything above 60 MB before it ever hits disk (raised from 8MB to
# accommodate short video clips; images are still tiny in comparison)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024

ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "webm"}

# Create upload folder if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load trained model once at startup
MODEL_PATH = "emotion_model.keras"
model = None
model_load_error = None
try:
    model = load_model(MODEL_PATH)
except Exception as exc:  # pragma: no cover - startup diagnostics only
    model_load_error = str(exc)

# Change these labels if your model uses a different class order
emotion_labels = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
]

# Model input size the network was trained on
IMG_SIZE = (128, 128)


def allowed_file(filename, allowed_extensions):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in allowed_extensions
    )


def unique_upload_path(original_filename):
    ext = secure_filename(original_filename).rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    return filename, os.path.join(app.config["UPLOAD_FOLDER"], filename)


# ---------------- Home Page ----------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- Image / Webcam Prediction ----------------

@app.route("/predict", methods=["POST"])
def predict():

    if model is None:
        return render_template(
            "index.html",
            error=f"Model failed to load on the server: {model_load_error}",
        )

    if "image" not in request.files:
        return render_template("index.html", error="No image uploaded.")

    file = request.files["image"]

    if file.filename == "":
        return render_template("index.html", error="Please select an image.")

    if not allowed_file(file.filename, ALLOWED_IMAGE_EXTENSIONS):
        return render_template(
            "index.html",
            error="Unsupported file type. Please upload a PNG, JPG, JPEG, WEBP, or BMP image.",
        )

    filename, filepath = unique_upload_path(file.filename)
    file.save(filepath)

    try:
        # Load image (model expects 128x128 grayscale)
        img = image.load_img(filepath, target_size=IMG_SIZE, color_mode="grayscale")

        # Convert to array and normalize
        img_array = image.img_to_array(img) / 255.0

        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = model.predict(img_array, verbose=0)

        predicted_index = int(np.argmax(prediction))
        emotion = emotion_labels[predicted_index]
        confidence = round(float(np.max(prediction) * 100), 2)

        # Full per-class breakdown, sorted highest first, for a richer UI
        all_scores = sorted(
            (
                {"label": label, "score": round(float(score) * 100, 2)}
                for label, score in zip(emotion_labels, prediction[0])
            ),
            key=lambda item: item["score"],
            reverse=True,
        )

        # Build a downloadable PDF report for this session
        report_filename = f"report_{uuid.uuid4().hex}.pdf"
        report_filepath = os.path.join(app.config["UPLOAD_FOLDER"], report_filename)
        build_report(
            output_path=report_filepath,
            source_type="Image",
            source_filename=file.filename,
            dominant_emotion=emotion,
            top_confidence=confidence,
            distribution=all_scores,
            tmp_dir=app.config["UPLOAD_FOLDER"],
        )

        return render_template(
            "index.html",
            prediction=emotion,
            confidence=confidence,
            all_scores=all_scores,
            image_path=url_for("static", filename=f"uploads/{filename}"),
            report_path=url_for("static", filename=f"uploads/{report_filename}"),
        )

    except Exception as e:
        return render_template("index.html", error=f"Prediction failed: {e}")


# ---------------- Video Prediction + Speech-to-Text ----------------

@app.route("/predict_video", methods=["POST"])
def predict_video():

    if model is None:
        return render_template(
            "index.html",
            error=f"Model failed to load on the server: {model_load_error}",
        )

    if "video" not in request.files:
        return render_template("index.html", error="No video uploaded.")

    file = request.files["video"]

    if file.filename == "":
        return render_template("index.html", error="Please select a video.")

    if not allowed_file(file.filename, ALLOWED_VIDEO_EXTENSIONS):
        return render_template(
            "index.html",
            error="Unsupported video type. Please upload MP4, MOV, AVI, MKV, or WEBM.",
        )

    filename, filepath = unique_upload_path(file.filename)
    file.save(filepath)

    try:
        # 1) Face + emotion analysis across sampled frames
        result = analyze_video(filepath, model, emotion_labels, IMG_SIZE)

        # 2) Speech-to-text on the video's audio track (best-effort — a
        #    video with no/unclear audio still returns emotion results)
        transcript, transcript_error = video_to_transcript(
            filepath, app.config["UPLOAD_FOLDER"]
        )

        # 3) Build a combined PDF report (emotion timeline + transcript)
        report_filename = f"report_{uuid.uuid4().hex}.pdf"
        report_filepath = os.path.join(app.config["UPLOAD_FOLDER"], report_filename)
        top = result["distribution"][0]
        build_report(
            output_path=report_filepath,
            source_type="Video",
            source_filename=file.filename,
            dominant_emotion=result["dominant_emotion"],
            top_confidence=top["score"],
            distribution=result["distribution"],
            timeline=result["timeline"],
            duration_seconds=result["duration_seconds"],
            frames_analyzed=result["frames_analyzed"],
            transcript=transcript,
            transcript_error=transcript_error,
            tmp_dir=app.config["UPLOAD_FOLDER"],
        )

        return render_template(
            "index.html",
            video_results=result,
            video_path=url_for("static", filename=f"uploads/{filename}"),
            transcript=transcript,
            transcript_error=transcript_error,
            report_path=url_for("static", filename=f"uploads/{report_filename}"),
        )

    except ValueError as e:
        return render_template("index.html", error=str(e))
    except Exception as e:
        return render_template("index.html", error=f"Video analysis failed: {e}")


@app.errorhandler(413)
def file_too_large(_e):
    return render_template(
        "index.html", error="File is too large (max 60 MB — trim your video and try again)."
    ), 413


# ---------------- Run ----------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
