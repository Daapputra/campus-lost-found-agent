import os
import json
import random
from datetime import date
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from keras.layers import TextVectorization

from src.preprocessing import clean_text
from src.matcher import SemanticItemMatcher

# Konfigurasi Halaman
st.set_page_config(
    page_title="Campus Lost Found Agent - UIN SGD Bandung",
    page_icon="🔍",
    layout="wide"
)

DATASET_PATH = "data/dataset_barang.csv"
INTENTS_PATH = "data/intents.json"

# --- LOAD MODEL & ENGINE (PAKE CACHE BIAR CEPET) ---
@st.cache_resource
def load_all_models():
    # Model Klasifikasi Kategori Barang
    tfidf_cat = joblib.load("models/tfidf_category.pkl")
    ml_cat = joblib.load("models/ml_category_model.pkl")
    enc_cat = joblib.load("models/category_encoder.pkl")

    # Model Chatbot Basic ML
    chat_tfidf = joblib.load("models/chatbot_tfidf.pkl")
    chat_ml = joblib.load("models/chatbot_ml.pkl")
    intent_enc = joblib.load("models/intent_encoder.pkl")

    # Model Chatbot DL
    chat_dl = tf.keras.models.load_model("models/chatbot_dl.keras")
    vocab_dl = joblib.load("models/chatbot_dl_vocab.pkl")
    vec_dl = TextVectorization(max_tokens=500, output_mode="int", output_sequence_length=15)
    vec_dl.set_vocabulary(vocab_dl)

    # Semantic Matcher IndoBERT 
    matcher = SemanticItemMatcher(csv_path=DATASET_PATH)

    with open(INTENTS_PATH, "r", encoding="utf-8") as f:
        intents_data = json.load(f)["intents"]

    return {
        "tfidf_cat": tfidf_cat,
        "ml_cat": ml_cat,
        "enc_cat": enc_cat,
        "chat_tfidf":  chat_tfidf,
        "chat_ml": chat_ml,
        "intent_enc": intent_enc,
        "chat_dl": chat_dl,
        "vec_dl": vec_dl,
        "matcher": matcher,
        "intents": intents_data
    }

models = load_all_models()

# --- FUNGSI PREDIKSI ---
def predict_category(text: str) -> str:
    cleanned = clean_text(text, use_stemming=True)
    vec = models["tfidf_cat"]. transform([cleanned])
    pred = models["ml_cat"].predict(vec)[0]
    return models["enc_cat"].inverse_transform([pred])[0]

def predict_intent(text: str, mode: str = "Basic ML (TF-IDF + LogReg)"):
    cleanned = clean_text(text, use_stemming=True)
    if mode.startswith("Basic ML"):
        vec = models["chat_tfidf"].transform([cleanned])
        probs = models["chat_ml"].predict_proba(vec)[0]
    else:
        seq = models["vec_dl"](tf.constant([cleanned], dtype=tf.string))
        probs = models["chat_dl"].predict(seq, verbose=0)[0]

    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    tag = models["intent_enc"].inverse_transform([idx])[0]

    response_text = "Maaf, saya belum memahami maksud pesan tersebut."
    for item in models["intents"]:
        if item["tag"] == tag:
            response_text = random.choice(item["responses"])
            break
    return tag, confidence, response_text

# --- SIDEBAR: KONTROL ARSITEKTUR NLP ---
with st.sidebar:
    st.title("Campus Lost Found Agent")
    st.markdown("**UIN Sunan Gunung Djati Bandung**")
    st.divider()

    chatbot_mode = st.radio(
        "Pilih Engine Klasifikasi Intent Chatbot",
        ["Basic ML (TF-IDF + LogReg)", "Deep Learning (Embedding + NN)"],
        help="Bandingkan performa dua model percakapan secara langsung."
    )

    sim_threshold = st.slider(
        "Ambang Batas Kemiripan IndoBERT (%)",
        min_value=30, max_value=85, value=45, step=5
    )

    st.divider()
    st.caption("Pipeline Aktif:")
    st.markdown(
        "- **Preprocessing:** Sastrawi Stemming\n"
        "- **Klasifikasi:** TF-IDF + Logistic Regression\n"
        "- **Semantic Search:** 'indobenchmark/indobert-base-p1'\n"
        "- **Dialog Agent:** Hybrid Intent + Semantic Retrieval"
    )

# --- HEADER UTAMA ---
st.title("🔍 Campus Lost & Found Agent")
st.caption("Asisten Cerdas Pencarian & Pelaporan Barang Hilang - Lingkungan Kampus UIN SGD Bandung")
# Styling CSS 
st.markdown("""
<style>
.stTabs [data-baseweb="tab-list"] {
    gap: 8px !important;
    background-color: #f0f2f6 !important;
    padding: 6px !important;
    border-radius: 12px !important;
    width: fit-content !important;
}
.stTabs button[data-baseweb="tab"] {
    background-color: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 8px !important;
    padding: 8px 18px !important;
    color: #31333F !important;
    transition: all 0.2s ease !important;
    height: auto !important;
}
.stTabs button[data-baseweb="tab"] p {
    font-weight: 600 !important;
    font-size: 14px !important;
    margin: 0 !important;
}
.stTabs button[data-baseweb="tab"]:hover {
    background-color: #e2e8f0 !important;
    color: #0f172a !important;
}
.stTabs button[aria-selected="true"] {
    background-color: #262730 !important;
    border-color: #262730 !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.15) !important;
}
.stTabs button[aria-selected="true"] p {
    color: #ffffff !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

tab_chat, tab_lapor, tab_data = st.tabs([
    "Asisten Chatbot & Pencocokan",
    "Buat Laporan Baru",
    "Daftar Barang Kampus"
])

# ==========================================
# TAB 1: CHATBOT & INDOBERT SEMANTIC MATCHING
# ==========================================

with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Assalamu'alaikum, Saya **Lost & Found Agent UIN SGD Bandung**. Ceritakan barang yang hilang (contoh: *'Botol minum biru ketinggalan di Gedung FST'*) atau tanyakan prosedur pengambilan barang.",
                "meta": None,
                "matches": None
            }
        ]

    if len(st.session_state.messages) > 2:
        chat_box = st.container(height=420, border=True)
    else:
        chat_box = st.container()

    with chat_box:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("meta"):
                    st.caption(msg["meta"])
                if msg.get("matches") is not None and not msg["matches"].empty:
                    st.markdown("**🔎 Kandidat Barang Temuan Paling Mirip (IndoBERT):**")
                    for _, row in msg["matches"].iterrows():
                        with st.container(border=True):
                            c1, c2 = st.columns([4, 1])
                            c1.markdown(f"**[{row['report_id']}] {row['item_name'].title()} ({row['color']})** - Lokasi: '{row['location']}'")
                            c1.write(row["description"])
                            c2.metric("Kemiripan", f"{row['similarity_score']:.1%}")
    
    # Tombol contoh cepat (hanya tampil saat belum ada chat dari user)
    quick_prompt = None
    if len(st.session_state.messages) == 1:
        st.caption("Atau coba klik contoh pertanyaan berikut:")
        q1, q2, q3 = st.columns(3)
        if q1.button("Kunci motor hilang di parkiran", use_container_width=True):
            quick_prompt = "Saya kehilangan kunci motor Honda hitam di parkiran gerbang depan"
        if q2.button("Botol minum biru di FST", use_container_width=True):
            quick_prompt = "Botol minum biru ketinggalan di Gedung FST"
        if q3.button("Cara ambil barang temuan", use_container_width=True):
            quick_prompt = "Gimana cara ambil barang temuan?"

    # Baris bawah: kotak ketik chat (kiri) + tombol bersihkan chat (kanan)
    col_input, col_reset = st.columns([6, 1])
    with col_input:
        user_input = st.chat_input("Ketik pesan atau deskripsi barang hilang di UIN SGD...")
    with col_reset:
        if st.button("🗑️ Reset", use_container_width=True, help="Bersihkan riwayat percakapan"):
            del st.session_state["messages"]
            st.rerun()

    prompt = user_input or quick_prompt
    if prompt:
        # Tampilkan pesan user DI DALAM chat_box (bukan di bawah kotak input)
        st.session_state.messages.append({"role": "user", "content": prompt})
        with chat_box:
            with st.chat_message("user"):
                st.markdown(prompt)

        # Proses NLP Agent
        tag, conf, bot_reply = predict_intent(prompt, chatbot_mode)
        pred_cat = predict_category(prompt)

        # Menjalankan IndoBERT Semantic Matching jika user mencari/melaporkan kehilangan atau panjang kalimat >= 4 kata
        matches_df = pd.DataFrame()
        if tag in ["lapor_hilang", "cek_status"] or len(prompt.split()) >= 4:
            raw_matches = models["matcher"].search_matches(prompt, top_k=3)
            if not raw_matches.empty:
                matches_df = raw_matches[raw_matches["similarity_score"] >= (sim_threshold / 100.0)]

        meta_info = f"Engine: {chatbot_mode} | Intent: '{tag}' ({conf:.1%}) | Prediksi Kategori: '{pred_cat}'"

        # Tampilkan balasan bot DI DALAM chat_box juga
        with chat_box:
            with st.chat_message("assistant"):
                st.markdown(bot_reply)
                st.caption(meta_info)
                if not matches_df.empty:
                    st.markdown("**🔎 Kandidat Barang Temuan Paling Mirip (IndoBERT):**")
                    for _, row in matches_df.iterrows():
                        with st.container(border=True):
                            c1, c2 = st.columns([4, 1])
                            c1.markdown(f"**[{row['report_id']}] {row['item_name'].title()} ({row['color']})** - Lokasi: '{row['location']}'")
                            c1.write(row["description"])
                            c2.metric("Kemiripan", f"{row['similarity_score']:.1%}")
                elif tag == "lapor_hilang":
                    st.info("Belum ditemukan barang temuan di atas ambang batas kemiripan saat ini. Silakan isi tab **Buat Laporan Baru** agar tercatat di sistem.")

        st.session_state.messages.append({
            "role": "assistant",
            "content": bot_reply,
            "meta": meta_info,
            "matches": matches_df
        })
        if quick_prompt:
            st.rerun()

# ==========================================
# TAB 2: FORM LAPORAN BARU (AUTO-KLASIFIKASI)
# ==========================================
with tab_lapor:
    st.subheader("Formulir Pelaporan Barang Hilang / Temuan")
    st.write("Kategori barang akan di prediksi secara otomatis menggunakan model **TF-IDF + Logistic Regression**.")

    with st.form("form_laporan", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            jenis = st.selectbox("Jenis Laporan", ["lost (Kehilangan Barang)", "found (Menemukan Barang)"])
            nama_barang = st.text_input("Nama Barang", placeholder="Contoh: Tumbler Eiger")
            warna = st.text_input("Warna Dominan", placeholder="Contoh: Hitam / Biru Tua")

        with col2:
            lokasi = st.text_input("Lokasi Kejadian (Area UIN SGD)", placeholder="Contoh: Masjid Ikomah / Gedung FST")
            tanggal = st.date_input("Tanggal Kejadian", value=date.today())

        deskripsi = st.text_area(
            "Deskripsi Lengkap / Ciri khusus", 
            placeholder="Contoh: Tertinggal di dekat tempat wudhu, ada stiker himpunan di bodi botol..."
        )
        submitted = st.form_submit_button("Simpan dan Analisis Laporan", type="primary")

    if submitted:
        if not nama_barang.strip() or not lokasi.strip() or not deskripsi.strip():
            st.warning("Harap lengkapi minimal Nama Barang, Lokasi dan Deskripsi terlebih dahulu.")
        else:
            # Prediksi kategori barang otomatis dengan model ML
            teks_gabungan = f"{nama_barang} {warna} {deskripsi}"
            pred_kategori  = predict_category(teks_gabungan)

            # Baca dataset dan buat ID laporan baru otomatis
            df_curr = pd.read_csv(DATASET_PATH)
            new_id = f"RPT-{len(df_curr) + 1:04d}"
            report_type = "lost" if jenis.startswith("lost") else "found"

            # Buat 1 baris data baru sesuai urutan kolom di dataset_barang.csv
            new_row = pd.DataFrame([{
                "report_id": new_id,
                "report_type": report_type,
                "item_name": nama_barang.strip(),
                "category": pred_kategori,
                "description": deskripsi.strip(),
                "color": warna.strip() if warna.strip() else "tidak diketahui",
                "location": lokasi.strip(),
                "event_date": str(tanggal),
                "match_group": 0
            }])

            # Gabungkan ke dataset lama lalu simpan ke file csv
            df_update = pd.concat([df_curr, new_row],ignore_index=True)
            df_update.to_csv(DATASET_PATH, index=False)

            # Refresh memori IndoBERT jika laporan berjenis "found"
            if report_type == "found":
                with st.spinner("Memperbarui indeks pencarian IndoBERT..."):
                    models["matcher"].refresh_database()

            st.success(
                f"Laporan berhasil disimpan dengan ID **{new_id}**! "
                f"Sistem memprediksi kategori barang: **{pred_kategori}**."
            )

# ==========================================
# TAB 3: DATABASE BARANG KAMPUS
# ==========================================
with tab_data:
    st.subheader("Database Laporan Barang Hilang dan Temuan UIN SGD")
    df_all = pd.read_csv(DATASET_PATH)

    # Ringkasan statistik
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Laporan", len(df_all))
    m2.metric("Barang Hilang (Lost)", int((df_all["report_type"] == "lost").sum()))
    m3.metric("Barang Ditemukan (Found)", int((df_all["report_type"] == "found").sum()))

    st.divider()

    # Filter interaktif
    f1, f2, f3 = st.columns(3)
    with f1:
        filter_type = st.selectbox("Filter Jenis Laporan", ["Semua", "lost", "found"])
    with f2:
        daftar_kategori = ["Semua"] + sorted(df_all["category"].dropna().unique().tolist())
        filter_cat = st.selectbox("Filter Kategori", daftar_kategori)
    with f3:
        keyword = st.text_input("Cari Nama / Lokasi / Deskripsi", placeholder="Contoh: FST, dompet, hitam...")

    # Terapkan fiter ke DataFrame
    df_view = df_all.copy()
    if filter_type != "Semua":
        df_view = df_view[df_view["report_type"] == filter_type]
    if filter_cat != "Semua":
        df_view = df_view[df_view["category"] == filter_cat]
    if keyword.strip():
        kw = keyword.strip()
        mask = (
            df_view["item_name"].astype(str).str.contains(kw, case=False, na=False, regex=False) | 
            df_view["location"].astype(str).str.contains(kw, case=False, na=False, regex=False) |
            df_view["description"].astype(str).str.contains(kw, case=False, na=False, regex=False)
        )
        df_view = df_view[mask]

    # Urutkan dari laporan terbaru di paling atas
    df_view = df_view.iloc[::-1]

    st.caption(f"Menampilkan **{len(df_view)}** dari **{len(df_all)}** total laporan.")
    st.dataframe(
        df_view[["report_id", "report_type", "item_name", "category", "color", "location", "event_date", "description"]],
        use_container_width=True,
        hide_index=True
    )
