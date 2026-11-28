
from pathlib import Path
from datetime import datetime
import sqlite3
import json


# ==========================================
# KONFIGURASI DATABASE
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DB_PATH = PROJECT_DIR / "database" / "history.db"

CLASS_NAMES = [
    "Bercak Cokelat",
    "Daun Sehat",
    "Blas Daun",
    "Hawar Daun",
]


# ==========================================
# KONEKSI DATABASE
# ==========================================

def get_connection():
    """Membuat koneksi ke database SQLite."""

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# ==========================================
# MEMBUAT TABEL
# ==========================================

def init_db():
    """Membuat tabel riwayat jika belum tersedia."""

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                confidence_threshold REAL NOT NULL,
                detection_count INTEGER NOT NULL,
                avg_confidence REAL NOT NULL,
                class_counts TEXT NOT NULL,
                detections TEXT NOT NULL
            )
        """)

        connection.commit()


# ==========================================
# MENYIMPAN HASIL DETEKSI
# ==========================================

def save_detection(
    source_name,
    source_type,
    confidence_threshold,
    detections
):
    """Menyimpan satu proses deteksi ke database."""

    class_counts = {
        name: 0 for name in CLASS_NAMES
    }

    confidence_scores = []

    for detection in detections:

        class_name = detection.get(
            "class_name",
            "Kelas Tidak Dikenal"
        )

        class_counts[class_name] = (
            class_counts.get(class_name, 0) + 1
        )

        score = float(
            detection.get("confidence", 0)
        )

        confidence_scores.append(score)

    detection_count = len(detections)

    average_confidence = (
        sum(confidence_scores) / detection_count
        if detection_count > 0
        else 0
    )

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    with get_connection() as connection:

        cursor = connection.execute(
            """
            INSERT INTO detection_history (
                created_at,
                source_name,
                source_type,
                confidence_threshold,
                detection_count,
                avg_confidence,
                class_counts,
                detections
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                source_name,
                source_type,
                confidence_threshold,
                detection_count,
                average_confidence,
                json.dumps(class_counts, ensure_ascii=False),
                json.dumps(detections, ensure_ascii=False)
            )
        )

        connection.commit()

        return cursor.lastrowid


# ==========================================
# MENGAMBIL RIWAYAT DETEKSI
# ==========================================

def get_history(limit=200):
    """Mengambil riwayat deteksi terbaru."""

    with get_connection() as connection:

        if limit is None:
            rows = connection.execute(
                """
                SELECT * FROM detection_history
                ORDER BY id DESC
                """
            ).fetchall()

        else:
            rows = connection.execute(
                """
                SELECT * FROM detection_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,)
            ).fetchall()

    history = []

    for row in rows:

        item = dict(row)

        item["class_counts"] = json.loads(
            item["class_counts"]
        )

        item["detections"] = json.loads(
            item["detections"]
        )

        history.append(item)

    return history

