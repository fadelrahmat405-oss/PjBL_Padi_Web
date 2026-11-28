
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px

from modules.database import get_history, CLASS_NAMES


def render_history_page():

    st.subheader("Riwayat Pemeriksaan")

    history = get_history(limit=None)

    if not history:
        st.info("Belum ada riwayat pemeriksaan.")
        return

    # =====================================
    # MENGHITUNG STATISTIK
    # =====================================

    total_checks = len(history)

    total_objects = sum(
        item["detection_count"] for item in history
    )

    valid_records = [
        item for item in history
        if item["detection_count"] > 0
    ]

    total_confidence = sum(
        item["avg_confidence"] * item["detection_count"]
        for item in valid_records
    )

    average_confidence = (
        total_confidence / total_objects
        if total_objects > 0 else 0
    )

    # =====================================
    # KARTU RINGKASAN
    # =====================================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Pemeriksaan",
        total_checks
    )

    col2.metric(
        "Total Objek Terdeteksi",
        total_objects
    )

    col3.metric(
        "Rata-rata Confidence",
        f"{average_confidence * 100:.2f}%"
    )

    st.divider()

    # =====================================
    # DISTRIBUSI KELAS
    # =====================================

    st.subheader("Distribusi Penyakit")

    class_totals = {
        name: 0 for name in CLASS_NAMES
    }

    for item in history:
        for class_name, count in item["class_counts"].items():

            class_totals[class_name] = (
                class_totals.get(class_name, 0) + count
            )

    chart_data = pd.DataFrame({
        "Penyakit": list(class_totals.keys()),
        "Jumlah Deteksi": list(class_totals.values())
    })

    fig = px.bar(
        chart_data,
        x="Penyakit",
        y="Jumlah Deteksi",
        color="Penyakit",
        text="Jumlah Deteksi",
        title="Distribusi Prediksi Penyakit Daun Padi"
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title="Kategori",
        yaxis_title="Jumlah Prediksi"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Grafik menunjukkan jumlah prediksi model dari "
        "riwayat pemeriksaan, bukan prevalensi penyakit "
        "sebenarnya di lapangan."
    )

    st.divider()

    # =====================================
    # TABEL RIWAYAT
    # =====================================

    st.subheader("Daftar Riwayat")

    table_data = []

    for item in history:

        try:
            date_value = datetime.fromisoformat(
                item["created_at"]
            ).strftime("%d-%m-%Y %H:%M")

        except ValueError:
            date_value = item["created_at"]

        table_data.append({
            "Waktu": date_value,
            "Nama Gambar": item["source_name"],
            "Sumber": item["source_type"],
            "Confidence": (
                f"{item['confidence_threshold'] * 100:.0f}%"
            ),
            "Objek Terdeteksi": item["detection_count"]
        })

    dataframe = pd.DataFrame(table_data)

    st.dataframe(
        dataframe,
        use_container_width=True,
        hide_index=True
    )
