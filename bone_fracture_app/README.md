# Bone Fracture Detection Assistant (Flask + YOLOv8)

A Flask web app that wraps your trained `best.pt` YOLOv8 segmentation model
with:
- **Image upload** analysis
- **Live browser webcam** capture and analysis
- **Patient-friendly suggestions** (immediate care, typical treatment,
  and post-clearance exercises) per detected fracture type

⚠️ **Not a medical device.** This is an educational/demo tool. It must
never replace a doctor's diagnosis. The app always shows a disclaimer with
results.

## 1. Project structure

```
bone_fracture_app/
├── app.py                 # Flask backend + inference + suggestion engine
├── best.pt                # Your trained YOLOv8 weights (already included)
├── train.py                # Optional: script to retrain/fine-tune the model
├── requirements.txt
├── templates/
│   └── index.html
├── static/
│   ├── css/style.css
│   └── js/main.js
└── uploads/                # Analyzed frames are saved here (auto-created)
```

## 2. Setup

Requires Python 3.9+.

```bash
cd bone_fracture_app
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

- On a **remote server**, use `http://<server-ip>:5000`.
- Webcam capture uses `navigator.mediaDevices.getUserMedia`, which browsers
  only allow on `https://` or `http://localhost` — if you deploy remotely,
  put it behind HTTPS (e.g. via nginx + Let's Encrypt, or a tunneling tool
  like ngrok) or the "Start Camera" button will fail.

## 4. How it works

- `app.py` loads `best.pt` once at startup with `ultralytics.YOLO`.
- `/predict/upload` — accepts a multipart image file, runs inference,
  returns the annotated image (base64 JPEG) + detections + suggestions.
- `/predict/webcam` — accepts a JSON `{ "image": "data:image/jpeg;base64,..." }`
  captured from the browser canvas, same inference pipeline.
- `SUGGESTIONS` in `app.py` maps each fracture class (elbow, fingers,
  forearm, humerus, shoulder, wrist) to immediate-care steps, typical
  treatment, and post-clearance exercises. Matching is fuzzy (substring),
  so it still works if your class names differ slightly (e.g.
  `"wrist positive"` vs `"wrist"`).
- Detection confidence threshold defaults to `CONF_THRESHOLD = 0.25` in
  `app.py` — lower it (e.g. `0.1`, as your notebook used) if you want more
  sensitive detections, at the cost of more false positives.

## 5. Customizing the medical guidance

Edit the `SUGGESTIONS` dictionary in `app.py`. Each entry supports:

```python
"wrist": {
    "summary": "...",
    "immediate_care": ["...", "..."],
    "treatment": "...",
    "exercises": ["...", "..."],
}
```

If your model's `model.names` differ from the six classes already covered,
add matching keys, or rely on the built-in fallback (generic "see a
doctor" guidance) that fires for any unrecognized class.

## 6. Retraining (optional)

Your `best.pt` was trained for 10 epochs in the original notebook, which
is a good starting point but likely under-trained for production accuracy.
`train.py` is the same training call extracted from your notebook, cleaned
up with more epochs and early stopping — run it (ideally with a GPU) if you
want to improve accuracy, then copy the resulting weights over `best.pt`.

## 7. Notes / limitations

- The dataset's known classes (from your notebook) are: `elbow positive`,
  `fingers positive`, `forearm fracture`, `humerus`, `humerus fracture`,
  `shoulder fracture`, `wrist positive`. The suggestion engine is written
  around these.
- The app saves every analyzed frame into `uploads/` for your own
  debugging/audit trail — delete or disable this (`cv2.imwrite` line in
  `app.py`) if you don't want that.
- For a real clinical deployment you'd want: user authentication, HTTPS,
  a proper database instead of a suggestions dict, validated treatment
  content reviewed by a clinician, and logging/monitoring — this app is a
  functional starting point, not a compliant medical product.
