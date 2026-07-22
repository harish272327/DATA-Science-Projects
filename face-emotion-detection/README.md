# Facial Emotion Detection — Flask Website

A Flask app that detects emotion from a **face photo, webcam capture, or
video clip** using a trained Keras CNN (`emotion_model.keras`), and for
video also **converts speech to text** and generates a **downloadable PDF
report**.

## Features

- 📁 **Photo upload** — classify emotion from a single image.
- 📷 **Webcam capture** — snap a photo in-browser and classify it.
- 🎥 **Video upload** — samples ~1 frame/second (up to 40 frames), detects
  the face in each frame, classifies its emotion, and builds an
  emotion-over-time timeline plus an overall distribution.
- 🗣️ **Speech-to-text** — extracts the audio track from an uploaded video
  and transcribes it (free Google Web Speech API by default, with an
  optional fully-offline PocketSphinx fallback).
- 📄 **PDF report generation** — every analysis (photo or video) produces a
  polished, downloadable PDF with the detected emotion(s), confidence
  charts, the emotion timeline (video), and the transcript (video).

## What's in here

```
app.py                  Flask server + routes (/predict, /predict_video)
video_utils.py           Frame sampling, face detection, emotion aggregation
speech_utils.py          Audio extraction (moviepy) + transcription (SpeechRecognition)
report_utils.py          Matplotlib charts + fpdf2 PDF report builder
emotion_model.keras      Trained model (128x128 grayscale input, 7 classes)
templates/index.html     Single-page UI (photo / webcam / video tabs)
static/css/style.css     Styling
requirements.txt         Python dependencies
Procfile / runtime.txt   For Heroku-style deployment
```

Emotion classes (in the order the model was trained on):
`Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise`

## Run it locally

1. Create a virtual environment (Python 3.11 recommended, matching `runtime.txt`):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate      # Windows: .venv\Scripts\activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. **ffmpeg** is required for the video/speech-to-text features (`moviepy`
   uses it to extract audio). Most systems already have it; if not:
   - macOS: `brew install ffmpeg`
   - Ubuntu/Debian: `sudo apt install ffmpeg`
   - Windows: [download a build](https://ffmpeg.org/download.html) and add
     it to your PATH.
   If `moviepy` can't find a system ffmpeg, it will try to auto-download a
   static binary on first run (needs internet access once).

4. Run the app:
   ```bash
   python app.py
   ```

5. Open **http://localhost:5000** in your browser.
   - The webcam tab needs a "secure context" — `localhost` and `127.0.0.1`
     work; a plain network IP (e.g. `192.168.x.x`) will not, unless served
     over HTTPS.
   - The speech-to-text feature calls Google's free Web Speech API and
     needs outbound internet access from wherever the Flask server runs.

## Using the video feature

1. Click the **🎥 Upload Video** tab.
2. Choose a short clip (MP4/MOV/AVI/MKV/WEBM, under 60 MB — keep it under
   ~30 seconds for fast results, since every sampled frame runs through the
   CNN and the whole audio track gets transcribed).
3. Click **Analyze Video**. This can take up to a minute depending on clip
   length and server speed.
4. You'll get: the dominant emotion, a per-class confidence bar chart, a
   frame-by-frame emotion timeline, the speech-to-text transcript, and a
   **Download Full PDF Report** button.

## Deploying

The included `Procfile` (`web: gunicorn app:app`) works with any
Heroku-style platform (Heroku, Render, Railway, Fly.io, etc.):

1. Push this folder to a Git repo.
2. Connect it to your platform of choice, set the Python version from
   `runtime.txt`, and deploy.
3. **Make sure the platform image has `ffmpeg` installed** — on Heroku add
   the community `heroku-buildpack-ffmpeg-latest` buildpack; other platforms
   usually just need an `apt` package (`ffmpeg`) in their build config.
4. Make sure the platform's filesystem allows writes to `static/uploads/`
   (most container platforms have ephemeral storage, which is fine —
   uploaded files and generated reports don't need to persist).
5. Video analysis + transcription is CPU/time-intensive — on constrained
   free-tier dynos, keep demo clips short and consider raising the
   platform's request timeout.

## Design notes / what changed from the base version

- **Video pipeline (`video_utils.py`)** samples frames at ~1fps (capped at
  40 frames per video) rather than every frame, so a request stays fast and
  predictable regardless of clip length. Uses OpenCV's bundled Haar cascade
  for face detection — no extra model download needed.
- **Speech-to-text (`speech_utils.py`)** extracts a 16kHz mono WAV with
  `moviepy`/ffmpeg, then transcribes with `SpeechRecognition`. Tries the
  free Google Web Speech API first; if that's unreachable (e.g. offline
  server) it falls back to local PocketSphinx if installed. Every failure
  mode (no audio track, unclear speech, no internet) returns a friendly
  message instead of crashing the request.
- **PDF reports (`report_utils.py`)** render matplotlib charts to PNG and
  embed them in an `fpdf2` document alongside a summary table and the
  transcript — one function (`build_report`) is reused for both photo and
  video sessions.
- **Unique filenames** for all uploads (`uuid4`) so concurrent users never
  overwrite each other's files.
- **File type + size validation** for both images and videos, with a
  60&nbsp;MB cap (raised from 8&nbsp;MB to accommodate short clips) and a
  proper 413 error page instead of a server crash.
- **Switched to `opencv-python-headless`** — this is a server app with no
  GUI, and the headless wheel avoids missing-`libGL` errors on minimal
  server/container images.
- **Graceful model-load failure** — if `emotion_model.keras` fails to load,
  the site shows a clear error instead of crashing on startup.
- **Per-class confidence bars** for both photos and videos, so you can see
  how confident the model actually was, not just the top label.

## Notes / things to double-check

- The model expects **128×128 grayscale** input — this matches what
  `app.py` sends it for both photos and video frames. If you retrain the
  model with a different input size or class order, update `IMG_SIZE` and
  `emotion_labels` in `app.py` to match.
- I wasn't able to run the model or the video/audio pipeline end-to-end in
  this sandbox (no TensorFlow/ffmpeg/network access to a real video here),
  so I unit-tested the chart + PDF report generation with synthetic data
  (works correctly) and reviewed the video/speech code carefully by
  inspection, but please do a local smoke test — upload a face photo, then
  a short video with speech — before presenting or deploying.
- Google's free Web Speech API has an informal rate limit; for a live demo
  with judges, do a test run beforehand so you're not hitting it cold.
