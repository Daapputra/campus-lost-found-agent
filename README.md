# Campus Lost & Found Agent

Asisten cerdas berbasis Natural Language Processing (NLP) untuk pencarian, pencocokan semantik, dan pelaporan barang hilang maupun temuan di lingkungan kampus UIN Sunan Gunung Djati Bandung.

Aplikasi ini menggabungkan klasifikasi teks berbasis Machine Learning, arsitektur Deep Learning, serta pencarian semantik menggunakan model pre-trained Transformer Bahasa Indonesia (**IndoBERT**) dalam satu antarmuka web interaktif berbasis Streamlit.

---

## Fitur Utama

1. **Asisten Chatbot & Pencocokan Semantik (Hybrid Retrieval)**
   - Memahami maksud percakapan pengguna (*intent recognition*) untuk keluhan kehilangan, pelaporan temuan, prosedur klaim, hingga lokasi posko penitipan.
   - Menyediakan perbandingan langsung dua arsitektur chatbot: **Basic ML (TF-IDF + Logistic Regression)** dan **Deep Learning (Embedding + Dense Neural Network)**.
   - Mencocokkan deskripsi barang hilang dari pengguna terhadap seluruh data barang temuan menggunakan **Hybrid Semantic Search** (60% IndoBERT Mean-Pooled Embedding + 40% TF-IDF Cosine Similarity) dengan ambang batas kemiripan yang dapat disesuaikan.

2. **Formulir Pelaporan dengan Auto-Klasifikasi**
   - Memprediksi kategori barang secara otomatis ke dalam 9 kategori (*Aksesori, Alat Tulis, Barang Lainnya, Dompet, Handphone, Kartu Identitas, Kunci, Laptop, Tas*) menggunakan pipeline Sastrawi Stemming + TF-IDF + Logistic Regression.
   - Menyimpan laporan baru ke dataset lokal dengan penomoran ID otomatis (`RPT-xxxx`).
   - Memperbarui indeks vektor IndoBERT & TF-IDF di memori secara *real-time* ketika laporan barang temuan baru masuk, sehingga langsung dapat dicari tanpa memulai ulang server.

3. **Daftar Barang Kampus Interaktif**
   - Menampilkan ringkasan statistik jumlah total laporan, barang hilang (`lost`), dan barang ditemukan (`found`).
   - Dilengkapi filter multi-kriteria berdasarkan jenis laporan, kategori barang, serta pencarian kata kunci pada nama barang, lokasi, dan deskripsi.

---

## Arsitektur & Alur Pipeline NLP

```text
Input Pengguna (Bahasa Indonesia)
        |
        +---> [1. Preprocessing] Sastrawi Stopword Removal & Stemming
        |           |
        |           +---> [2a. Klasifikasi Kategori] TF-IDF + Logistic Regression
        |           +---> [2b. Klasifikasi Intent]   Basic ML (LogReg) / Deep Learning (Embedding + NN)
        |
        +---> [3. Semantic Retrieval] indobenchmark/indobert-base-p1 (60%) + TF-IDF (40%)
                    |
                    v
        [4. Hybrid Dialog Output] Respon Intent + Top-K Kandidat Barang Temuan
```

---

## Evaluasi Model

Berikut ringkasan performa model yang dievaluasi pada notebook pelatihan di direktori `notebooks/`:

| Tugas | Arsitektur / Model | Dataset | Metrik Evaluasi |
| :--- | :--- | :--- | :--- |
| Klasifikasi Kategori Barang | TF-IDF (1-2 gram) + Logistic Regression | 422 data, 9 kelas (split 80/20) | Akurasi Test: 100.00% |
| Klasifikasi Kategori Barang | Word Embedding + Bidirectional LSTM | 422 data, 9 kelas (split 80/20) | Akurasi Test: 97.65% |
| Klasifikasi Intent Chatbot | TF-IDF (1-2 gram) + Logistic Regression | 55 pola, 7 intent (split 80/20) | Akurasi Test: 72.73% |
| Klasifikasi Intent Chatbot | Embedding + GlobalAveragePooling1D + Dense NN | 55 pola, 7 intent (split 80/20) | Akurasi Test: 54.55% |
| Pencocokan Semantik Barang | IndoBERT (`indobenchmark/indobert-base-p1`) | 81 pasangan uji (`match_group > 0`) | Top-1: 71.60% / Top-3: 86.42% |

*Catatan: Pada implementasi produksi (`src/matcher.py`), IndoBERT digabungkan dengan TF-IDF (bobot 60:40) serta penekanan fitur nama barang dan warna untuk meningkatkan presisi pencocokan entitas spesifik.*

---

## Struktur Proyek

```text
campus-lost-found-agent/
|-- app.py                             # Aplikasi utama Streamlit (UI & integrasi pipeline)
|-- requirements.txt                   # Daftar dependensi Python
|-- data/
|   |-- dataset_barang.csv             # Dataset laporan barang hilang dan temuan
|   |-- intents.json                   # Pola percakapan dan respon chatbot
|-- models/
|   |-- tfidf_category.pkl             # Vectorizer TF-IDF klasifikasi kategori
|   |-- ml_category_model.pkl          # Model Logistic Regression klasifikasi kategori
|   |-- category_encoder.pkl           # LabelEncoder kategori barang
|   |-- chatbot_tfidf.pkl              # Vectorizer TF-IDF chatbot ML
|   |-- chatbot_ml.pkl                 # Model Logistic Regression chatbot ML
|   |-- intent_encoder.pkl             # LabelEncoder intent chatbot
|   |-- chatbot_dl.keras               # Model Neural Network chatbot DL
|   |-- chatbot_dl_vocab.pkl           # Kosakata TextVectorization chatbot DL
|-- notebooks/
|   |-- klasifikasi_ml_dl.ipynb        # Eksperimen & pelatihan klasifikasi ML vs BiLSTM
|   |-- chatbot_training.ipynb         # Eksperimen & pelatihan chatbot ML vs DL
|   |-- transformers_matching.ipynb    # Eksperimen tokenisasi WordPiece & evaluasi IndoBERT
|-- src/
    |-- preprocessing.py               # Pipeline pembersihan teks & Sastrawi stemming
    |-- matcher.py                     # Engine SemanticItemMatcher (IndoBERT + TF-IDF)
    |-- localize_uin.py                # Skrip lokalisasi nama gedung/area kampus UIN SGD
    |-- tambah_data_uin.py             # Skrip penambahan pasangan data realistis
    |-- terjemahkan_dataset.py         # Skrip normalisasi istilah dataset ke Bahasa Indonesia
    |-- sesuaikan_nama.py              # Skrip validasi konsistensi warna barang dan deskripsi
```

---

## Tech Stack

- **Bahasa Pemrograman:** Python 3
- **Antarmuka Web:** Streamlit
- **NLP & Preprocessing:** PySastrawi, NLTK, Regex
- **Machine Learning:** scikit-learn, Joblib, Pandas, NumPy
- **Deep Learning & Transformers:** TensorFlow / Keras, PyTorch, Hugging Face Transformers (`indobenchmark/indobert-base-p1`)

---

## Cara Menjalankan Secara Lokal

### 1. Clone Repository

```bash
git clone https://github.com/<username>/campus-lost-found-agent.git
cd campus-lost-found-agent
```

### 2. Buat & Aktifkan Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependensi

```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi Streamlit

```bash
streamlit run app.py
```

Aplikasi akan berjalan secara default di `http://localhost:8501`.

> **Catatan Performa:** Pada pemuatan pertama, aplikasi akan mengunduh bobot pre-trained `indobenchmark/indobert-base-p1` dari Hugging Face (jika belum tersimpan di cache lokal) dan menghitung embedding untuk seluruh data barang temuan. Model dan indeks disimpan menggunakan `@st.cache_resource` sehingga interaksi berikutnya berjalan cepat.

---

## Melatih Ulang Model (Opsional)

Jika kamu memodifikasi `data/dataset_barang.csv` atau `data/intents.json`, jalankan ulang notebook berikut untuk memperbarui artefak di direktori `models/`:

1. `notebooks/klasifikasi_ml_dl.ipynb` untuk memperbarui model klasifikasi kategori barang.
2. `notebooks/chatbot_training.ipynb` untuk memperbarui model intent chatbot (Basic ML dan Deep Learning).
