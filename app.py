from pathlib import Path
from io import BytesIO
import hashlib

import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image

from modules.detector import load_model, predict_image
from modules.database import init_db, save_detection
from modules.history_view import render_history_page


# =========================================================
# 1. KONFIGURASI DASAR
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "best.pt"
GALLERY_DIR = PROJECT_DIR / "assets" / "images" / "contoh"

MAX_FILE_SIZE = 10 * 1024 * 1024

CLASS_FOLDERS = {
    "Bercak Cokelat": "BrownSpot",
    "Daun Sehat": "Healthy",
    "Blas Daun": "LeafBlast",
    "Hawar Daun": "LeafBlight",
}

CLASS_COLORS = {
    "Bercak Cokelat": "#C65D35",
    "Daun Sehat": "#26965D",
    "Blas Daun": "#D69B2D",
    "Hawar Daun": "#8B65B5",
}


# =========================================================
# 2. MATERI REKOMENDASI BERDASARKAN HASIL DETEKSI
# =========================================================
#
# Informasi ini akan ditampilkan otomatis setelah deteksi.
# Rekomendasi yang muncul hanya untuk kelas yang terdeteksi.
#
# Catatan:
# LeafBlight belum dipastikan secara spesifik sebagai
# hawar daun bakteri. Materi HDB di bawah harus dikonfirmasi
# dengan definisi kelas pada dataset.
# =========================================================

DISEASE_RECOMMENDATIONS = {

    "Bercak Cokelat": {
        "cause": (
            "Bercak cokelat pada padi umumnya disebabkan oleh "
            "jamur Bipolaris oryzae. Dalam beberapa referensi "
            "pertanian, organisme ini juga disebut "
            "Helminthosporium oryzae."
        ),

        "symptoms": [
            "Bercak berbentuk bulat atau oval pada permukaan daun.",
            "Bercak umumnya berwarna cokelat.",
            "Bagian tengah bercak dapat berwarna abu-abu atau putih.",
            "Pada serangan berat, bercak dapat meluas dan menyebabkan "
            "bagian daun mengering."
        ],

        "prevention": [
            "Gunakan benih padi yang sehat dan berkualitas.",
            "Gunakan varietas yang memiliki ketahanan sesuai "
            "kondisi wilayah.",
            "Perbaiki kesuburan tanah sebelum dan selama budidaya.",
            "Lakukan pemupukan berimbang, terutama dengan "
            "memperhatikan kecukupan unsur kalium.",
            "Jaga pengairan dan drainase lahan dengan baik.",
            "Bersihkan sisa tanaman terinfeksi dan jaga sanitasi sawah."
        ],

        "management": [
            "Amati apakah bercak bertambah luas atau muncul "
            "pada daun lainnya.",
            "Periksa kondisi kesuburan tanah dan riwayat pemupukan.",
            "Pastikan kebutuhan air tanaman terpenuhi.",
            "Apabila serangan berkembang, konsultasikan tindakan "
            "pengendalian kepada penyuluh atau petugas pertanian.",
            "Penggunaan fungisida harus mengikuti rekomendasi "
            "petugas dan label produk yang terdaftar."
        ],

        "references": [
            (
                "Buku Saku Brigade Pangan Edisi 2 - Kementerian Pertanian",
                "https://repository.pertanian.go.id/bitstreams/"
                "af8652d3-275f-4f0e-ac64-e19598d87c75/download"
            )
        ]
    },

    "Blas Daun": {
        "cause": (
            "Penyakit blas disebabkan oleh jamur "
            "Pyricularia oryzae, yang juga dikenal dengan "
            "nama Magnaporthe oryzae."
        ),

        "symptoms": [
            "Bercak pada daun umumnya berbentuk belah ketupat "
            "atau memanjang dengan ujung meruncing.",
            "Bagian tengah bercak dapat berwarna putih keabu-abuan.",
            "Tepi bercak biasanya berwarna cokelat.",
            "Bercak yang membesar dapat bergabung dan menyebabkan "
            "daun terlihat seperti terbakar."
        ],

        "prevention": [
            "Gunakan benih padi yang sehat dan berkualitas.",
            "Pilih varietas tahan blas yang sesuai dengan wilayah.",
            "Lakukan pemupukan nitrogen dan kalium secara berimbang.",
            "Hindari penggunaan nitrogen yang berlebihan.",
            "Hindari jarak tanam yang terlalu rapat.",
            "Jaga kebersihan lahan dari gulma dan sisa tanaman "
            "yang terinfeksi.",
            "Lakukan pengamatan tanaman secara berkala."
        ],

        "management": [
            "Amati apakah bercak semakin meluas atau muncul "
            "pada daun lainnya.",
            "Periksa kondisi pemupukan, terutama penggunaan nitrogen.",
            "Periksa jarak tanam dan kondisi lingkungan pertanaman.",
            "Kelola sisa tanaman terinfeksi sesuai anjuran petugas.",
            "Jika penyakit terus berkembang, konsultasikan "
            "penggunaan fungisida terdaftar kepada petugas pertanian."
        ],

        "references": [
            (
                "Buku Saku Brigade Pangan Edisi 2 - Kementerian Pertanian",
                "https://repository.pertanian.go.id/bitstreams/"
                "af8652d3-275f-4f0e-ac64-e19598d87c75/download"
            ),
            (
                "Pengendalian Penyakit Padi - Kementerian Pertanian",
                "https://pustaka.bppsdmp.pertanian.go.id/"
                "info-literasi/info-literasi-kendalikan-penyakit-padi-"
                "dengan-tepat-kunci-sukses-cegah-gagal-panen"
            )
        ]
    },

    "Hawar Daun": {
        "cause": (
            "Nama kelas LeafBlight pada model belum cukup untuk "
            "memastikan jenis patogennya. Jika kelas ini merujuk "
            "pada hawar daun bakteri padi, penyebabnya adalah "
            "bakteri Xanthomonas oryzae pv. oryzae."
        ),

        "symptoms": [
            "Pada hawar daun bakteri, gejala dapat dimulai "
            "dari ujung atau tepi daun.",
            "Bagian daun yang terserang berubah menjadi "
            "kuning hingga keputihan.",
            "Gejala dapat meluas dan menyebabkan daun mengering.",
            "Pada tanaman muda dapat muncul gejala layu atau kresek."
        ],

        "prevention": [
            "Gunakan benih dan bibit yang sehat.",
            "Gunakan varietas tahan yang sesuai dengan kondisi "
            "dan patotipe penyakit di wilayah setempat.",
            "Lakukan pemupukan berimbang dan hindari nitrogen "
            "yang berlebihan.",
            "Hindari jarak tanam yang terlalu rapat.",
            "Jaga kebersihan lahan dari sisa tanaman terinfeksi.",
            "Pantau kondisi tanaman secara berkala, terutama "
            "ketika kelembapan tinggi."
        ],

        "management": [
            "Periksa apakah perubahan warna dimulai dari ujung "
            "atau tepi daun.",
            "Amati apakah gejala meluas ke bagian daun lainnya.",
            "Periksa kondisi pemupukan dan pengelolaan air.",
            "Konsultasikan identifikasi penyakit kepada penyuluh "
            "atau petugas perlindungan tanaman.",
            "Tentukan tindakan pengendalian setelah jenis penyakit "
            "dikonfirmasi."
        ],

        "references": [
            (
                "Buku Saku Brigade Pangan Edisi 2 - Kementerian Pertanian",
                "https://repository.pertanian.go.id/bitstreams/"
                "af8652d3-275f-4f0e-ac64-e19598d87c75/download"
            ),
            (
                "Pengendalian Penyakit Padi - Kementerian Pertanian",
                "https://pustaka.bppsdmp.pertanian.go.id/"
                "info-literasi/info-literasi-kendalikan-penyakit-padi-"
                "dengan-tepat-kunci-sukses-cegah-gagal-panen"
            )
        ]
    },

    "Daun Sehat": {
        "cause": (
            "Daun Sehat bukan kategori penyakit. Kelas ini "
            "menunjukkan daun yang tidak memperlihatkan gejala "
            "penyakit yang dikenali model pada gambar."
        ),

        "symptoms": [
            "Tidak ditemukan gejala penyakit yang dikenali model.",
            "Daun tampak relatif normal pada area yang diamati.",
            "Tidak tampak bercak khas penyakit yang dikenali model."
        ],

        "prevention": [
            "Gunakan benih padi yang sehat dan berkualitas.",
            "Lakukan pemupukan berimbang sesuai kebutuhan tanaman.",
            "Pertahankan pengairan sesuai kondisi lahan.",
            "Jaga kebersihan lingkungan pertanaman.",
            "Lakukan pemeriksaan daun secara rutin."
        ],

        "management": [
            "Pertahankan pola pemeliharaan tanaman yang sudah baik.",
            "Tetap amati daun dan bagian tanaman lainnya.",
            "Lakukan pemeriksaan ulang apabila muncul perubahan "
            "warna, bercak, atau gejala kerusakan."
        ],

        "references": [
            (
                "Pengendalian Penyakit Padi - Kementerian Pertanian",
                "https://pustaka.bppsdmp.pertanian.go.id/"
                "info-literasi/info-literasi-kendalikan-penyakit-padi-"
                "dengan-tepat-kunci-sukses-cegah-gagal-panen"
            )
        ]
    }
}


# =========================================================
# 3. KONFIGURASI HALAMAN STREAMLIT
# =========================================================

st.set_page_config(
    page_title="Deteksi Penyakit Daun Padi",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="auto"
)


# =========================================================
# 4. CSS / TAMPILAN WEBSITE
# =========================================================

st.markdown("""
<style>

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 2rem;
    font-weight: 750;
    margin-bottom: 0.2rem;
}

.subtitle {
    color: var(--text-color);
    opacity: 0.75;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}

.section-title {
    font-size: 1.35rem;
    font-weight: 700;
    margin-top: 0.8rem;
    margin-bottom: 0.8rem;
}


/* Background sidebar dibuat solid dan tidak transparan */
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    color: #262730 !important;
    opacity: 1 !important;
}

/* Background area isi sidebar */
[data-testid="stSidebarContent"] {
    background-color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Warna tulisan sidebar */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #262730 !important;
}


.footer {
    text-align: center;
    opacity: 0.65;
    font-size: 0.8rem;
    margin-top: 2.5rem;
    padding: 1rem;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 5. INISIALISASI DATABASE
# =========================================================

init_db()


# =========================================================
# 6. MEMUAT MODEL YOLOv8n
# =========================================================

@st.cache_resource
def get_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}"
        )

    return load_model()


# =========================================================
# 7. FUNGSI BANTU
# =========================================================

def get_image_hash(image_bytes):
    """Membuat identitas unik dari gambar."""

    return hashlib.md5(image_bytes).hexdigest()


def get_gallery_images(class_folder):
    """Mengambil daftar gambar dari folder galeri."""

    folder = GALLERY_DIR / class_folder

    if not folder.exists():
        return []

    extensions = {".jpg", ".jpeg", ".png", ".webp"}

    return sorted([
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    ])


def format_confidence(value):
    return f"{value * 100:.2f}%"


def count_detections(detections):
    """Menghitung jumlah objek berdasarkan kelas."""

    counts = {}

    for detection in detections:
        name = detection["class_name"]
        counts[name] = counts.get(name, 0) + 1

    return counts


# =========================================================
# 8. REKOMENDASI OTOMATIS BERDASARKAN DETEKSI
# =========================================================

def display_disease_recommendations(detections):
    """
    Menampilkan rekomendasi berdasarkan kelas yang benar-benar
    muncul dalam hasil deteksi gambar.
    """

    grouped = {}

    for detection in detections:

        class_name = detection["class_name"]

        if class_name not in grouped:
            grouped[class_name] = []

        grouped[class_name].append(detection)

    st.markdown("---")
    st.markdown("## 🌱 Rekomendasi Berdasarkan Hasil Deteksi")

    st.write(
        "Informasi berikut disesuaikan secara otomatis "
        "dengan kelas yang ditemukan pada gambar."
    )

    for class_name, class_detections in grouped.items():

        advice = DISEASE_RECOMMENDATIONS.get(class_name)

        if advice is None:
            continue

        total = len(class_detections)

        highest_confidence = max(
            item["confidence"] for item in class_detections
        )

        average_confidence = sum(
            item["confidence"] for item in class_detections
        ) / total

        with st.container(border=True):

            st.markdown(f"### 🌾 {class_name}")

            col1, col2 = st.columns(2)

            with col1:
                st.metric("Jumlah Objek", total)

            with col2:
                st.metric(
                    "Rata-rata Confidence",
                    format_confidence(average_confidence)
                )

            st.caption(
                f"Confidence tertinggi: "
                f"{format_confidence(highest_confidence)}"
            )

            st.markdown("#### 1. Penyebab / Keterangan")
            st.write(advice["cause"])

            st.markdown("#### 2. Gejala Umum")

            for symptom in advice["symptoms"]:
                st.markdown(f"- {symptom}")

            st.markdown("#### 3. Pencegahan")

            for item in advice["prevention"]:
                st.markdown(f"- {item}")

            st.markdown("#### 4. Penanganan / Pengendalian Awal")

            for item in advice["management"]:
                st.markdown(f"- {item}")

            if class_name == "Daun Sehat":
                st.success(
                    "Model mengenali daun sebagai kelas Daun Sehat. "
                    "Tetap lakukan pemeriksaan rutin karena hasil "
                    "model tidak menjamin seluruh tanaman bebas penyakit."
                )

            elif class_name == "Hawar Daun":
                st.warning(
                    "Perhatian: kelas LeafBlight pada dataset belum "
                    "dipastikan secara khusus sebagai hawar daun bakteri. "
                    "Materi di atas berlaku jika label tersebut memang "
                    "merujuk pada hawar daun bakteri padi. Konfirmasikan "
                    "jenis penyakit sebelum menentukan pengendalian."
                )

            st.markdown("#### 5. Referensi")

            for title, url in advice["references"]:
                st.markdown(f"- [{title}]({url})")

    st.info(
        "Rekomendasi merupakan informasi edukasi dan pengendalian awal, "
        "bukan jaminan penyembuhan. Hasil deteksi perlu dikonfirmasi "
        "dengan pemeriksaan kondisi tanaman di lapangan. "
        "Penggunaan pestisida harus mengikuti petunjuk produk "
        "terdaftar dan arahan petugas pertanian."
    )


# =========================================================
# 9. MENJALANKAN PROSES DETEKSI
# =========================================================

def run_detection(
    image,
    image_hash,
    source_name,
    source_type,
    confidence
):
    """Menjalankan prediksi, lalu menyimpan hasil ke database."""

    try:

        model = get_model()

        with st.spinner("Sedang menganalisis gambar..."):

            annotated_image, detections = predict_image(
                model=model,
                image=image,
                confidence=confidence
            )

        # Simpan hasil ke database.
        database_saved = False
        database_error = None

        try:

            save_detection(
                source_name=source_name,
                source_type=source_type,
                confidence_threshold=confidence,
                detections=detections
            )

            database_saved = True

        except Exception as error:
            database_error = str(error)

        # Simpan hasil terbaru di session state.
        st.session_state["detection_result"] = {
            "original_image": image.copy(),
            "annotated_image": annotated_image,
            "detections": detections,
            "source_name": source_name,
            "source_type": source_type,
            "confidence": confidence,
            "image_hash": image_hash,
            "database_saved": database_saved,
            "database_error": database_error
        }

        if database_saved:
            st.success(
                "Analisis selesai. Hasil pemeriksaan berhasil "
                "disimpan ke database."
            )
        else:
            st.warning(
                "Analisis selesai, tetapi hasil belum berhasil "
                "disimpan ke database."
            )
            st.error(f"Kesalahan database: {database_error}")

    except Exception as error:

        st.error(
            f"Terjadi kesalahan saat menjalankan deteksi: {error}"
        )


# =========================================================
# 10. MENAMPILKAN HASIL DETEKSI
# =========================================================

def display_detection_result(result):

    detections = result["detections"]

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Hasil Deteksi</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f'Nama gambar: {result["source_name"]} | '
        f'Sumber: {result["source_type"]} | '
        f'Confidence: {format_confidence(result["confidence"])}'
    )

    # Gambar asli dan hasil deteksi.
    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Gambar Asli**")

        st.image(
            result["original_image"],
            use_container_width=True
        )

    with col2:

        st.markdown("**Hasil Deteksi YOLOv8n**")

        st.image(
            result["annotated_image"],
            use_container_width=True
        )

    # Status penyimpanan database.
    if result["database_saved"]:

        st.success("Riwayat pemeriksaan sudah tersimpan.")

    else:

        st.warning(
            "Hasil deteksi ini belum berhasil disimpan ke database."
        )

    # Tidak ada objek terdeteksi.
    if len(detections) == 0:

        st.warning(
            "Tidak ditemukan objek pada gambar dengan nilai "
            "confidence yang digunakan."
        )

        st.info(
            "Hasil ini tidak berarti daun pasti sehat. "
            "Model mungkin belum mengenali objek karena variasi gejala, "
            "ukuran objek, kondisi gambar, atau keterbatasan model."
        )

        st.markdown(
            "Cobalah memeriksa gambar yang sama menggunakan "
            "confidence lebih rendah, misalnya 0,10. "
            "Perlu diingat bahwa confidence yang lebih rendah "
            "juga dapat meningkatkan deteksi palsu."
        )

        return

    # -----------------------------------------------------
    # RINGKASAN HASIL
    # -----------------------------------------------------

    counts = count_detections(detections)

    total_objects = len(detections)

    average_confidence = sum(
        item["confidence"] for item in detections
    ) / total_objects

    st.markdown("### Ringkasan Pemeriksaan")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Objek", total_objects)

    with col2:
        st.metric(
            "Rata-rata Confidence",
            format_confidence(average_confidence)
        )

    with col3:
        st.metric("Jumlah Kelas", len(counts))

    # -----------------------------------------------------
    # TABEL DETAIL DETEKSI
    # -----------------------------------------------------

    st.markdown("### Detail Objek Terdeteksi")

    detection_table = []

    for index, item in enumerate(detections, start=1):

        detection_table.append({
            "No.": index,
            "Jenis Daun/Penyakit": item["class_name"],
            "Confidence": format_confidence(item["confidence"]),
            "Bounding Box": str(item["bbox"])
        })

    st.dataframe(
        pd.DataFrame(detection_table),
        use_container_width=True,
        hide_index=True
    )

    # -----------------------------------------------------
    # GRAFIK DISTRIBUSI
    # -----------------------------------------------------

    st.markdown("### Distribusi Hasil Deteksi")

    distribution = pd.DataFrame([
        {
            "Kelas": name,
            "Jumlah": total
        }
        for name, total in counts.items()
    ])

    fig = px.bar(
        distribution,
        x="Kelas",
        y="Jumlah",
        color="Kelas",
        color_discrete_map=CLASS_COLORS,
        text="Jumlah"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Kelas",
        yaxis_title="Jumlah Objek",
        height=350
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # -----------------------------------------------------
    # REKOMENDASI OTOMATIS
    # -----------------------------------------------------

    display_disease_recommendations(detections)


# =========================================================
# 11. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🌾 PADI DETECTION")

    st.caption("Sistem Multimedia Interaktif")

    st.divider()

    st.markdown("### Informasi Model")

    st.markdown("""
    **Model:** YOLOv8n

    **File:** `models/best.pt`

    **Perangkat:** CPU

    **Ukuran Input:** 640 × 640
    """)

    st.divider()

    st.markdown("### Pengaturan Deteksi")

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.10,
        step=0.05,
        help=(
            "Nilai confidence menentukan batas minimum "
            "keyakinan model untuk menerima suatu prediksi."
        )
    )

    st.caption(
        f"Confidence saat ini: {confidence:.2f}"
    )

    st.divider()

    st.markdown("### Tentang Sistem")

    st.caption(
        "Sistem ini membantu pengguna mengenali gejala penyakit "
        "daun padi menggunakan teknologi deep learning."
    )

    st.caption("Lokasi penelitian: Desa Pilohayanga")


# =========================================================
# 12. HEADER WEBSITE
# =========================================================

st.markdown(
    '<div class="main-title">'
    '🌾 Sistem Deteksi Penyakit Daun Padi'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Sistem Multimedia Interaktif Berbasis YOLOv8n '
    'untuk Deteksi Dini Penyakit Daun Padi'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# 13. NAVIGASI UTAMA
# =========================================================

tab_detection, tab_history, tab_guide = st.tabs([
    "🔍 Deteksi",
    "📊 Riwayat & Grafik",
    "📚 Panduan Penyakit"
])


# =========================================================
# 14. TAB DETEKSI
# =========================================================

with tab_detection:

    st.markdown(
        '<div class="section-title">'
        'Deteksi Penyakit Daun Padi'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Unggah foto daun padi atau pilih gambar contoh "
        "untuk menjalankan pemeriksaan menggunakan YOLOv8n."
    )

    source_mode = st.radio(
        "Pilih sumber gambar:",
        [
            "Unggah Foto Sendiri",
            "Contoh Gambar"
        ],
        horizontal=True
    )

    selected_image = None
    selected_name = None
    selected_bytes = None
    source_type = None

    # -----------------------------------------------------
    # MODE UNGGAH FOTO
    # -----------------------------------------------------

    if source_mode == "Unggah Foto Sendiri":

        uploaded_file = st.file_uploader(
            "Pilih gambar daun padi",
            type=["jpg", "jpeg", "png"],
            help="Format JPG, JPEG, atau PNG. Maksimal 10 MB.",
            max_upload_size=10
        )

        st.info("""
        **Kriteria gambar yang disarankan:**

        - Daun padi terlihat jelas.
        - Gejala penyakit terlihat pada gambar.
        - Pencahayaan cukup.
        - Gambar tidak buram atau terlalu gelap.
        - Daun tidak tertutup objek lain.
        """)

        if uploaded_file is not None:

            selected_bytes = uploaded_file.getvalue()

            if len(selected_bytes) > MAX_FILE_SIZE:

                st.error(
                    "Ukuran gambar melebihi batas maksimal 10 MB."
                )

            else:

                try:

                    selected_image = Image.open(
                        BytesIO(selected_bytes)
                    ).convert("RGB")

                    selected_name = uploaded_file.name
                    source_type = "Unggah Foto"

                except Exception:

                    st.error(
                        "File gambar tidak dapat dibaca. "
                        "Silakan gunakan gambar lain."
                    )

    # -----------------------------------------------------
    # MODE GALERI CONTOH
    # -----------------------------------------------------

    else:

        class_choice = st.selectbox(
            "Pilih kategori gambar:",
            list(CLASS_FOLDERS.keys())
        )

        folder_name = CLASS_FOLDERS[class_choice]

        gallery_images = get_gallery_images(folder_name)

        if not gallery_images:

            st.warning(
                f"Tidak ada gambar pada folder {folder_name}."
            )

        else:

            image_names = [
                image_path.name
                for image_path in gallery_images
            ]

            selected_gallery_name = st.selectbox(
                "Pilih gambar contoh:",
                image_names
            )

            selected_path = (
                GALLERY_DIR / folder_name / selected_gallery_name
            )

            try:

                selected_bytes = selected_path.read_bytes()

                selected_image = Image.open(
                    BytesIO(selected_bytes)
                ).convert("RGB")

                selected_name = selected_path.name
                source_type = "Contoh Gambar"

            except Exception:

                st.error(
                    "Gambar contoh tidak dapat dibuka."
                )

    # -----------------------------------------------------
    # PREVIEW DAN TOMBOL DETEKSI
    # -----------------------------------------------------

    current_image_hash = None

    if selected_image is not None:

        current_image_hash = get_image_hash(selected_bytes)

        if source_type == "Unggah Foto":

            st.markdown("### Preview Gambar")

            st.image(
                selected_image,
                caption=selected_name,
                use_container_width=True
            )

        else:

            st.image(
                selected_image,
                caption=f"Gambar contoh: {selected_name}",
                use_container_width=True
            )

        st.markdown("### Siap Melakukan Pemeriksaan")

        if st.button(
            "🔍 Mulai Deteksi",
            type="primary",
            use_container_width=True
        ):

            run_detection(
                image=selected_image,
                image_hash=current_image_hash,
                source_name=selected_name,
                source_type=source_type,
                confidence=confidence
            )

    # -----------------------------------------------------
    # MENAMPILKAN HASIL TERAKHIR
    # -----------------------------------------------------

    previous_result = st.session_state.get(
        "detection_result"
    )

    if (
        previous_result is not None
        and current_image_hash is not None
        and previous_result["image_hash"] == current_image_hash
    ):

        if previous_result["confidence"] != confidence:

            st.info(
                "Nilai confidence telah berubah. "
                "Hasil yang tampil masih menggunakan nilai sebelumnya. "
                "Klik Mulai Deteksi untuk memperbarui hasil."
            )

        display_detection_result(previous_result)


# =========================================================
# 15. TAB RIWAYAT DAN GRAFIK
# =========================================================

with tab_history:

    st.markdown(
        '<div class="section-title">'
        'Riwayat Pemeriksaan'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Halaman ini menampilkan catatan pemeriksaan "
        "dan grafik distribusi hasil deteksi."
    )

    render_history_page()


# =========================================================
# 16. TAB PANDUAN PENYAKIT
# =========================================================
#
# Tab ini berisi informasi umum untuk pembelajaran.
# Rekomendasi khusus berdasarkan gambar tetap muncul
# otomatis pada tab Deteksi.
# =========================================================

with tab_guide:

    st.markdown(
        '<div class="section-title">'
        'Panduan Umum Penyakit Daun Padi'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Halaman ini memberikan informasi umum tentang "
        "empat kelas yang digunakan dalam model."
    )

    # Bercak Cokelat
    with st.expander("🟤 Bercak Cokelat (BrownSpot)"):

        images = get_gallery_images("BrownSpot")

        if images:

            st.image(
                str(images[0]),
                caption="Contoh Bercak Cokelat",
                width=350
            )

        st.markdown("""
        Bercak cokelat umumnya disebabkan oleh jamur
        *Bipolaris oryzae*.

        Gejalanya berupa bercak bulat atau oval berwarna cokelat,
        dengan bagian tengah yang dapat berwarna lebih pucat.

        Penyakit ini dapat berhubungan dengan kondisi benih,
        kesuburan tanah, dan lingkungan pertanaman.
        """)

    # Daun Sehat
    with st.expander("🟢 Daun Sehat (Healthy)"):

        images = get_gallery_images("Healthy")

        if images:

            st.image(
                str(images[0]),
                caption="Contoh Daun Sehat",
                width=350
            )

        st.markdown("""
        Kelas Daun Sehat merupakan kategori daun yang tidak
        menunjukkan gejala penyakit yang dikenali oleh model.

        Kesehatan tanaman tetap perlu dijaga melalui benih
        berkualitas, pemupukan berimbang, pengelolaan air,
        dan pemantauan tanaman.
        """)

    # Blas Daun
    with st.expander("🟡 Blas Daun (LeafBlast)"):

        images = get_gallery_images("LeafBlast")

        if images:

            st.image(
                str(images[0]),
                caption="Contoh Blas Daun",
                width=350
            )

        st.markdown("""
        Penyakit blas disebabkan oleh jamur
        *Pyricularia oryzae*.

        Gejalanya berupa bercak berbentuk belah ketupat,
        dengan bagian tengah keabu-abuan dan tepi cokelat.

        Pengelolaan dilakukan melalui penggunaan varietas tahan,
        benih sehat, pemupukan berimbang, dan sanitasi lahan.
        """)

    # Hawar Daun
    with st.expander("🟣 Hawar Daun (LeafBlight)"):

        images = get_gallery_images("LeafBlight")

        if images:

            st.image(
                str(images[0]),
                caption="Contoh Hawar Daun dari Dataset",
                width=350
            )

        st.markdown("""
        Hawar daun merupakan nama umum untuk gejala kerusakan
        atau pengeringan jaringan daun.

        Salah satu penyakit penting pada padi adalah hawar daun
        bakteri yang disebabkan oleh
        *Xanthomonas oryzae* pv. *oryzae*.

        Namun, definisi kelas LeafBlight pada dataset harus
        dipastikan terlebih dahulu sebelum menyatakan bahwa
        model secara khusus mengenali hawar daun bakteri.
        """)

    st.warning(
        "Informasi pada tab ini merupakan materi umum. "
        "Rekomendasi sesuai kelas yang terdeteksi dapat dilihat "
        "secara otomatis setelah pemeriksaan gambar pada tab Deteksi."
    )

    st.markdown("### Referensi Umum")

    st.markdown("""
    - [Buku Saku Brigade Pangan Edisi 2 - Kementerian Pertanian](https://repository.pertanian.go.id/bitstreams/af8652d3-275f-4f0e-ac64-e19598d87c75/download)
    - [Pengendalian Penyakit Padi - Kementerian Pertanian](https://pustaka.bppsdmp.pertanian.go.id/info-literasi/info-literasi-kendalikan-penyakit-padi-dengan-tepat-kunci-sukses-cegah-gagal-panen)
    - [Rekomendasi Budi Daya Padi - Kementerian Pertanian](https://pustaka.bppsdmp.pertanian.go.id/info-literasi/info-teknologi-pengendalian-hama-dan-penyakit-padi-untuk-semua-ekosistem)
    """)


# =========================================================
# 17. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    <b>PjBL Multimedia</b><br>
    Sistem Deteksi Dini Penyakit Daun Padi Berbasis YOLOv8n<br>
    Desa Pilohayanga
</div>
""", unsafe_allow_html=True)
