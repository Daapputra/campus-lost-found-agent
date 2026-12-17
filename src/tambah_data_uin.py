import pandas as pd

CSV_PATH = "data/dataset_barang.csv"
df = pd.read_csv(CSV_PATH)

# Ambil nomor urut terakhir secara otomatis
next_id = len(df) + 1
next_group = int(df["match_group"].max()) + 1

# Daftar pasangan data 
# Format tiap item: (item_name, category, color, location, tanggal, desc_found, desc_lost)
pasangan_data = [
    (
        "topi Eiger", "Aksesori", "hitam", "Fakultas Ekonomi dan Bisnis Islam (FEBI)", "2026-12-17",
        "Ditemukan topi Eiger warna hitam dengan tulisan putih tertinggal di selasar gedung FEBI. Silakan ambil di pos satpam.",
        "Saya kehilangan topi Eiger warna hitam ada tulisan putih, terakhir dipakai di area FEBI."
    ),
    (
        "kunci motor Honda", "Kunci", "hitam", "Parkiran Motor Gerbang Depan", "2026-12-16",
        "Ketemu kunci motor matic Honda Beat hitam dengan gantungan kulit coklat masih menempel di parkiran gerbang depan.",
        "Kunci motor Honda saya hilang di parkiran motor gerbang depan, ada gantungan kulit warna coklat."
    ),
    (
        "dompet kulit pria", "Dompet", "coklat tua", "Masjid Ikomah", "2026-12-15",
        "Ada dompet kulit pria coklat tua ditemukan di dekat tempat wudhu Masjid Ikomah, berisi KTM dan beberapa lembar uang.",
        "Mohon bantuannya, dompet kulit coklat tua saya jatuh di sekitar tempat wudhu Masjid Ikomah."
    ),
    (
        "laptop Lenovo ThinkPad", "Laptop", "hitam", "Perpustakaan Pusat Rachmat Djatnika", "2026-12-14",
        "Ditemukan laptop Lenovo ThinkPad warna hitam di meja baca lantai 2 Perpustakaan Rachmat Djatnika, ada stiker Linux.",
        "Laptop Lenovo hitam saya tertinggal di ruang baca Perpustakaan Pusat Rachmat Djatnika, di covernya ada stiker Linux."
    ),
    (
        "handphone Samsung A54", "Handphone", "hitam", "Kantin Ma'had", "2026-12-14",
        "Barang temuan berupa HP Samsung warna hitam pakai casing bening tertinggal di meja Kantin Ma'had.",
        "Handphone Samsung saya warna hitam casing transparan ketinggalan waktu makan di Kantin Ma'had."
    ),
    (
        "KTM UIN SGD", "Kartu Identitas", "hijau", "Gedung Lecture Hall (GKB)", "2026-12-13",
        "Ditemukan Kartu Tanda Mahasiswa (KTM) UIN SGD Bandung warna hijau di koridor lantai 1 Lecture Hall.",
        "KTM UIN SGD saya jatuh di sekitar Gedung Lecture Hall, mohon infonya jika ada yang menemukan."
    ),
    (
        "tas ransel Eiger", "Tas", "abu-abu", "Gedung Student Center (SC)", "2026-12-12",
        "Ada tas ransel merk Eiger warna abu-abu tertinggal di kursi depan Gedung Student Center, berisi buku dan jaket.",
        "Tas punggung Eiger abu-abu milik saya lupa terbawa di depan Gedung Student Center."
    ),
    (
        "kotak pensil kain", "Alat Tulis", "biru navy", "Ruang Kelas FST 201", "2026-12-11",
        "Ditemukan tempat pensil kain biru navy berisi pulpen, tipe-x, dan penggaris di laci meja Ruang Kelas FST 201.",
        "Kotak pensil biru tua saya ketinggalan di dalam laci kelas FST 201 setelah kuliah."
    ),
    (
        "powerbank Anker", "Barang Lainnya", "putih", "Lab Komputer FST (Lab Informatika)", "2026-12-10",
        "Ketemu powerbank merk Anker warna putih lengkap dengan kabel Type-C pendek di meja Lab Informatika FST.",
        "Powerbank putih Anker beserta kabel charger Type-C saya tertinggal di Lab Komputer FST."
    ),
]

baris_baru = []
for item_name, cat, color, loc, tgl, desc_found, desc_lost in pasangan_data:
    # 1) Tambahkan baris FOUND
    baris_baru.append({
        "report_id": f"RPT-{next_id:04d}",
        "report_type": "found",
        "item_name": item_name,
        "category": cat,
        "description": desc_found,
        "color": color,
        "location": loc,
        "event_date": tgl,
        "match_group": next_group
    })
    next_id += 1

    # 2) Tambahkan baris LOST pasangannya
    baris_baru.append({
        "report_id": f"RPT-{next_id:04d}",
        "report_type": "lost",
        "item_name": item_name,
        "category": cat,
        "description": desc_lost,
        "color": color,
        "location": loc,
        "event_date": tgl,
        "match_group": next_group
    })
    next_id += 1
    next_group += 1

df_baru = pd.DataFrame(baris_baru)
df_hasil = pd.concat([df, df_baru], ignore_index=True)
df_hasil.to_csv(CSV_PATH, index=False)

print(f"Berhasil menambahkan {len(df_baru)} baris! Total data sekarang: {len(df_hasil)}")