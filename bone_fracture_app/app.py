"""
Bone Fracture Detection - Flask App
------------------------------------
Serves a trained YOLOv8 (best.pt) model for bone-fracture detection via:
  1. Image upload
  2. Live webcam capture (browser -> canvas -> base64 -> server)

Also returns simple, rule-based patient guidance (treatment/exercise
suggestions) per detected fracture type. This is NOT a medical device and
must not be used for real diagnosis - it is a demo/educational tool.
"""

import base64
import io
import os
import uuid
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
CONF_THRESHOLD = 0.25          # raise/lower to make detection stricter/looser
MAX_UPLOAD_MB = 10

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

print(f"[INFO] Loading model from {MODEL_PATH} ...")
model = YOLO(MODEL_PATH)
print(f"[INFO] Model loaded. Classes: {model.names}")

# --------------------------------------------------------------------------
# Patient guidance knowledge base
# --------------------------------------------------------------------------
# Keys are normalized (lowercase, "positive"/"fracture" stripped) fragments
# of the class names produced by the training dataset used in the notebook
# (elbow positive, fingers positive, forearm fracture, humerus fracture,
#  humerus, shoulder fracture, wrist positive). The lookup is fuzzy
# (substring match) so it keeps working even if class names differ slightly.
SUGGESTIONS = {
    "elbow": {
        "summary": "Possible elbow fracture.",
        "immediate_care": [
            "Immobilize the arm in a sling; avoid bending the elbow.",
            "Apply a cold pack (wrapped in cloth) for 15-20 minutes to reduce swelling.",
            "Do not attempt to straighten or force the joint.",
        ],
        "treatment": "Often treated with a cast/splint for non-displaced fractures; "
                     "displaced or joint-involving fractures may require surgical fixation.",
        "exercises": [
            "Gentle finger and wrist movement to maintain circulation (once cleared by a doctor).",
            "Passive elbow range-of-motion exercises only after cast removal, guided by a physiotherapist.",
        ],
    },
    "finger": {
        "summary": "Possible fracture in the fingers/hand.",
        "immediate_care": [
            "Buddy-tape the injured finger to an adjacent finger for support.",
            "Elevate the hand above heart level to reduce swelling.",
            "Remove rings before swelling worsens.",
        ],
        "treatment": "Usually splinting for 3-4 weeks; severe or displaced fractures may need "
                     "pinning or surgical fixation.",
        "exercises": [
            "Gentle tendon-gliding exercises once splinted, as advised by a hand therapist.",
            "Avoid gripping or heavy hand use until cleared.",
        ],
    },
    "forearm": {
        "summary": "Possible forearm (radius/ulna) fracture.",
        "immediate_care": [
            "Splint the forearm in the position found; do not try to realign it.",
            "Support with a sling and apply ice over (not directly on) the skin.",
        ],
        "treatment": "Cast immobilization for stable fractures (6-8 weeks); surgical plating for "
                     "displaced or both-bone fractures.",
        "exercises": [
            "Shoulder and finger movement during cast period to prevent stiffness.",
            "Supervised forearm rotation (pronation/supination) exercises after healing.",
        ],
    },
    "humerus": {
        "summary": "Possible humerus (upper arm) fracture.",
        "immediate_care": [
            "Support the arm close to the body with a sling.",
            "Avoid lifting or rotating the shoulder.",
            "Watch for numbness/tingling in the hand and seek urgent care if present (possible nerve involvement).",
        ],
        "treatment": "Many humeral shaft fractures heal with a functional brace; fractures near the "
                     "shoulder/elbow or displaced fractures may need surgical fixation.",
        "exercises": [
            "Pendulum shoulder exercises once pain allows, under physiotherapist guidance.",
            "Gradual progression to active range-of-motion after bracing/casting period.",
        ],
    },
    "shoulder": {
        "summary": "Possible shoulder/proximal humerus fracture.",
        "immediate_care": [
            "Immobilize with a sling; avoid raising the arm.",
            "Apply ice for the first 24-48 hours to control swelling.",
        ],
        "treatment": "Non-displaced fractures often treated conservatively with a sling; complex or "
                     "displaced fractures may require surgery.",
        "exercises": [
            "Early gentle pendulum exercises to prevent frozen shoulder (as tolerated).",
            "Progressive rotator-cuff strengthening after clearance from an orthopedist.",
        ],
    },
    "wrist": {
        "summary": "Possible wrist fracture (e.g., distal radius).",
        "immediate_care": [
            "Splint the wrist in the position found and elevate above the heart.",
            "Ice the area for 15-20 minutes at a time.",
        ],
        "treatment": "Cast for 4-6 weeks for stable fractures; surgical fixation (plate/pins) for "
                     "displaced or unstable fractures.",
        "exercises": [
            "Finger and elbow motion during immobilization to prevent stiffness.",
            "Wrist range-of-motion and grip-strengthening exercises after cast removal.",
        ],
    },
}

GENERAL_DISCLAIMER = (
    "This AI analysis is for educational/demo purposes only and is NOT a medical diagnosis. "
    "Always consult a qualified doctor or visit an emergency department for proper evaluation, "
    "especially if there is severe pain, visible deformity, numbness, or loss of pulse."
)

NO_FRACTURE_MESSAGE = (
    "No fracture was clearly detected at the current confidence threshold. "
    "This does not rule out an injury -- if there is pain, swelling, or reduced movement, "
    "please still consult a medical professional and consider an in-person X-ray."
)


def get_suggestion(class_name: str) -> dict:
    """Fuzzy-match a YOLO class name to a suggestion entry."""
    normalized = class_name.lower().replace("positive", "").replace("fracture", "").strip()
    for key, entry in SUGGESTIONS.items():
        if key in normalized or normalized in key:
            return entry
    # Fallback generic guidance if class name isn't recognized
    return {
        "summary": f"Possible abnormality detected: {class_name}.",
        "immediate_care": [
            "Immobilize and avoid using the affected area.",
            "Apply ice and elevate if possible.",
        ],
        "treatment": "Please have this evaluated by a doctor for a precise treatment plan.",
        "exercises": ["Avoid exercising the area until assessed by a medical professional."],
    }


# --------------------------------------------------------------------------
# Inference helpers
# --------------------------------------------------------------------------
def run_inference(image_bgr: np.ndarray):
    """Run YOLO inference on a BGR numpy image, return (annotated_b64, detections)."""
    results = model.predict(source=image_bgr, conf=CONF_THRESHOLD, verbose=False)
    r = results[0]

    annotated_bgr = r.plot()  # BGR numpy array with boxes/masks drawn
    ok, buf = cv2.imencode(".jpg", annotated_bgr)
    annotated_b64 = base64.b64encode(buf).decode("utf-8")

    detections = []
    seen_classes = set()
    if r.boxes is not None and len(r.boxes) > 0:
        for box in r.boxes:
            class_id = int(box.cls)
            class_name = model.names[class_id]
            confidence = float(box.conf)
            detections.append({
                "class_name": class_name,
                "confidence": round(confidence * 100, 1),
            })
            seen_classes.add(class_name)

    suggestions = [
        {"class_name": c, **get_suggestion(c)} for c in sorted(seen_classes)
    ]

    return annotated_b64, detections, suggestions


def decode_upload_to_bgr(file_storage) -> np.ndarray:
    file_bytes = np.frombuffer(file_storage.read(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return img


def decode_base64_to_bgr(data_url: str) -> np.ndarray:
    # data_url looks like "data:image/jpeg;base64,/9j/4AAQ..."
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    file_bytes = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    return img


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict/upload", methods=["POST"])
def predict_upload():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    img_bgr = decode_upload_to_bgr(file)
    if img_bgr is None:
        return jsonify({"error": "Could not decode image. Please upload a valid image file."}), 400

    return _predict_and_respond(img_bgr)


@app.route("/predict/webcam", methods=["POST"])
def predict_webcam():
    payload = request.get_json(silent=True)
    if not payload or "image" not in payload:
        return jsonify({"error": "No image data provided."}), 400

    try:
        img_bgr = decode_base64_to_bgr(payload["image"])
    except Exception:
        return jsonify({"error": "Invalid base64 image data."}), 400

    if img_bgr is None:
        return jsonify({"error": "Could not decode webcam frame."}), 400

    return _predict_and_respond(img_bgr)


def _predict_and_respond(img_bgr: np.ndarray):
    annotated_b64, detections, suggestions = run_inference(img_bgr)

    # Optionally persist the frame for audit/debugging
    fname = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.jpg"
    cv2.imwrite(os.path.join(UPLOAD_DIR, fname), img_bgr)

    response = {
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        "detections": detections,
        "suggestions": suggestions,
        "disclaimer": GENERAL_DISCLAIMER,
    }
    if not detections:
        response["message"] = NO_FRACTURE_MESSAGE

    return jsonify(response)


if __name__ == "__main__":
    # host=0.0.0.0 so it's reachable on your local network (e.g. from a phone)
    app.run(host="0.0.0.0", port=5000, debug=True)
