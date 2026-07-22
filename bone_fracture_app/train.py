"""
Retraining script (optional).
------------------------------
Your uploaded `best.pt` is already a trained YOLOv8 segmentation model
(from your notebook, ~10 epochs on the "Bone Fracture Detection" Roboflow
dataset). You do NOT need to run this to use the Flask app.

Use this only if you want to retrain from scratch or fine-tune further,
e.g. with more epochs or more data. Run in an environment with a GPU
(Colab, Kaggle, or a local CUDA machine) for reasonable training speed.
"""

from ultralytics import YOLO

# Start from a pretrained YOLOv8 segmentation checkpoint (transfer learning),
# or replace with 'best.pt' to continue training your existing weights.
model = YOLO("yolov8n-seg.pt")

if __name__ == "__main__":
    results = model.train(
        data="path/to/bone fracture detection.v4-v4.yolov8/data.yaml",  # update this path
        epochs=50,        # notebook used 10; more epochs generally improve accuracy
        imgsz=640,
        batch=8,           # raise if you have GPU memory to spare
        patience=15,       # early stopping
        project="runs/segment",
        name="fracture-detector",
    )

    # Trained weights will be saved to:
    #   runs/segment/fracture-detector/weights/best.pt
    # Copy that file into this app's folder (replacing best.pt) to deploy it.
    print("Training complete. Best weights at:", results.save_dir / "weights" / "best.pt")
