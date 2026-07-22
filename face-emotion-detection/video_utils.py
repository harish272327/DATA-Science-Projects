"""
Video emotion analysis helpers.

Samples frames from an uploaded video at roughly one frame per second
(capped, so a long clip doesn't stall the server), runs the same
face-detector + CNN pipeline used for photos on every sampled frame, and
returns an aggregated timeline the UI/report can render.
"""

import os

import cv2
import numpy as np

# Bundled with opencv-python, no extra download needed
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)

# Don't process more than this many frames per video (keeps request time and
# server load predictable regardless of video length).
MAX_SAMPLED_FRAMES = 40


def _preprocess_face(face_gray, img_size):
    face = cv2.resize(face_gray, img_size)
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=-1)   # channel dim
    face = np.expand_dims(face, axis=0)    # batch dim
    return face


def analyze_video(video_path, model, emotion_labels, img_size):
    """
    Returns a dict:
      {
        "timeline": [{"time": 0.0, "emotion": "Happy", "confidence": 91.2}, ...],
        "distribution": [{"label": "Happy", "score": 42.1}, ...]   # avg % across frames
        "dominant_emotion": "Happy",
        "frames_analyzed": 12,
        "frames_with_face": 10,
        "duration_seconds": 8.4,
      }
    Raises ValueError with a user-friendly message on failure.
    """
    if not os.path.exists(video_path):
        raise ValueError("Uploaded video could not be found on the server.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file. Try a different format (mp4 recommended).")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_seconds = round(total_frames / fps, 2) if fps else 0.0

    # Sample ~1 frame per second, but never more than MAX_SAMPLED_FRAMES
    frame_interval = max(1, int(round(fps)))
    if total_frames > 0 and (total_frames // frame_interval) > MAX_SAMPLED_FRAMES:
        frame_interval = max(1, total_frames // MAX_SAMPLED_FRAMES)

    timeline = []
    score_sums = np.zeros(len(emotion_labels), dtype="float64")
    frames_with_face = 0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_idx % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = _face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
            )

            timestamp = round(frame_idx / fps, 2)

            if len(faces) > 0:
                # Largest detected face = the main subject
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                face_crop = gray[y:y + h, x:x + w]

                face_input = _preprocess_face(face_crop, img_size)
                prediction = model.predict(face_input, verbose=0)[0]

                score_sums += prediction
                frames_with_face += 1

                predicted_index = int(np.argmax(prediction))
                timeline.append({
                    "time": timestamp,
                    "emotion": emotion_labels[predicted_index],
                    "confidence": round(float(prediction[predicted_index]) * 100, 2),
                })
            else:
                timeline.append({"time": timestamp, "emotion": "No face detected", "confidence": 0.0})

            if len(timeline) >= MAX_SAMPLED_FRAMES:
                break

        frame_idx += 1

    cap.release()

    if frames_with_face == 0:
        raise ValueError(
            "No face was detected in any sampled frame. Try a clearer, front-facing video."
        )

    avg_scores = score_sums / frames_with_face
    distribution = sorted(
        (
            {"label": label, "score": round(float(score) * 100, 2)}
            for label, score in zip(emotion_labels, avg_scores)
        ),
        key=lambda item: item["score"],
        reverse=True,
    )
    dominant_emotion = distribution[0]["label"]

    return {
        "timeline": timeline,
        "distribution": distribution,
        "dominant_emotion": dominant_emotion,
        "frames_analyzed": len(timeline),
        "frames_with_face": frames_with_face,
        "duration_seconds": duration_seconds,
    }
