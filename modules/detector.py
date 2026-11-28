
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO


# ==================================================
# KONFIGURASI MODEL
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "best.pt"

# Nama kelas model diterjemahkan untuk tampilan website.
CLASS_LABELS = {
    0: "Bercak Cokelat",
    1: "Daun Sehat",
    2: "Blas Daun",
    3: "Hawar Daun",
}


# ==================================================
# MEMUAT MODEL YOLOv8n
# ==================================================

def load_model():
    """Memuat model YOLOv8n dari folder models."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))
    return model


# ==================================================
# PROSES DETEKSI GAMBAR
# ==================================================

def predict_image(model, image: Image.Image, confidence=0.25):
    """
    Mendeteksi penyakit daun padi pada gambar.

    Mengembalikan:
    - Gambar hasil anotasi bounding box.
    - Daftar objek yang berhasil dideteksi.
    """

    if not isinstance(image, Image.Image):
        raise TypeError("Input harus berupa gambar PIL.")

    if not 0 < confidence <= 1:
        raise ValueError("Confidence harus lebih dari 0 dan maksimal 1.")

    # Konversi gambar menjadi RGB.
    image_rgb = image.convert("RGB")

    # Jalankan model menggunakan CPU.
    results = model.predict(
        source=image_rgb,
        imgsz=640,
        conf=confidence,
        device="cpu",
        verbose=False
    )

    if not results:
        raise RuntimeError("Model tidak menghasilkan hasil deteksi.")

    result = results[0]

    detections = []

    # Ambil hasil bounding box.
    if result.boxes is not None and len(result.boxes) > 0:

        for box in result.boxes:

            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())

            coordinates = box.xyxy[0].tolist()
            x1, y1, x2, y2 = [
                int(value) for value in coordinates
            ]

            detection = {
                "class_id": class_id,
                "class_name": CLASS_LABELS.get(
                    class_id, "Kelas Tidak Dikenal"
                ),
                "confidence": score,
                "bbox": [x1, y1, x2, y2]
            }

            detections.append(detection)

    # Buat gambar hasil anotasi.
    annotated = np.array(image_rgb)
    annotated = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)

    for detection in detections:

        x1, y1, x2, y2 = detection["bbox"]

        label = (
            f'{detection["class_name"]} '
            f'{detection["confidence"]:.2f}'
        )

        # Gambar bounding box.
        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 180, 0),
            2
        )

        # Tulis nama kelas dan confidence.
        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 180, 0),
            2
        )

    # Kembalikan gambar ke format RGB.
    annotated = cv2.cvtColor(
        annotated,
        cv2.COLOR_BGR2RGB
    )

    annotated_image = Image.fromarray(annotated)

    return annotated_image, detections
