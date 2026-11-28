
from pathlib import Path
import random
import shutil

# ==========================================
# KONFIGURASI FOLDER
# ==========================================

DATASET_DIR = Path(
    r"C:\Users\Advan\OneDrive\Documents\semester 5\multimedia\TUBES\dataset_padi_v2"
)

TRAIN_IMAGES = DATASET_DIR / "train" / "images"
TRAIN_LABELS = DATASET_DIR / "train" / "labels"

PROJECT_DIR = Path(__file__).resolve().parent
GALLERY_DIR = PROJECT_DIR / "assets" / "images" / "contoh"

# Nama kelas sesuai data.yaml
CLASSES = {
    0: "BrownSpot",
    1: "Healthy",
    2: "LeafBlast",
    3: "LeafBlight",
}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

JUMLAH_PER_KELAS = 3


# ==========================================
# MEMERIKSA FOLDER DATASET
# ==========================================

if not TRAIN_IMAGES.is_dir():
    raise FileNotFoundError(
        f"Folder gambar tidak ditemukan: {TRAIN_IMAGES}"
    )

if not TRAIN_LABELS.is_dir():
    raise FileNotFoundError(
        f"Folder anotasi tidak ditemukan: {TRAIN_LABELS}"
    )

# Mencocokkan nama file gambar dengan label.
image_by_stem = {}

for image_path in TRAIN_IMAGES.iterdir():
    if (
        image_path.is_file()
        and image_path.suffix.lower() in IMAGE_EXTENSIONS
    ):
        image_by_stem[image_path.stem] = image_path


# ==========================================
# MEMBACA ANOTASI YOLO
# ==========================================

annotations = []

for label_path in sorted(TRAIN_LABELS.glob("*.txt")):

    image_path = image_by_stem.get(label_path.stem)

    if image_path is None:
        continue

    class_ids = set()

    try:
        with label_path.open("r", encoding="utf-8") as file:
            for line in file:
                parts = line.strip().split()

                if not parts:
                    continue

                class_id = int(float(parts[0]))
                class_ids.add(class_id)

    except (ValueError, OSError):
        print(f"Label dilewati karena tidak valid: {label_path.name}")
        continue

    if class_ids:
        annotations.append((image_path, class_ids))


# ==========================================
# MEMILIH DAN MENYALIN GAMBAR
# ==========================================

GALLERY_DIR.mkdir(parents=True, exist_ok=True)

selected_images = set()

print("\n=== PEMILIHAN GAMBAR GALERI ===")

for class_id, class_name in CLASSES.items():

    # Prioritaskan gambar yang seluruh anotasinya
    # berasal dari satu kelas yang sama.
    pure_candidates = [
        image for image, ids in annotations
        if ids == {class_id}
    ]

    # Jika belum cukup, gunakan gambar yang memiliki
    # kelas target meskipun terdapat kelas lain.
    mixed_candidates = [
        image for image, ids in annotations
        if class_id in ids and len(ids) > 1
    ]

    rng = random.Random(42 + class_id)

    rng.shuffle(pure_candidates)
    rng.shuffle(mixed_candidates)

    available = [
        image for image in pure_candidates
        if image not in selected_images
    ]

    available += [
        image for image in mixed_candidates
        if image not in selected_images
    ]

    chosen = available[:JUMLAH_PER_KELAS]

    destination = GALLERY_DIR / class_name
    destination.mkdir(parents=True, exist_ok=True)

    for image_path in chosen:
        shutil.copy2(
            image_path,
            destination / image_path.name
        )
        selected_images.add(image_path)

    print(
        f"{class_name}: {len(chosen)} gambar berhasil disalin"
    )

    if len(chosen) < JUMLAH_PER_KELAS:
        print(
            f"  Peringatan: hanya tersedia {len(chosen)} "
            f"gambar yang memenuhi kriteria."
        )

print("\nPemilihan gambar galeri selesai!")
print(f"Lokasi galeri: {GALLERY_DIR}")
