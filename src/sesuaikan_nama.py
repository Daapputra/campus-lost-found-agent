import re
import random
import pandas as pd

CSV_PATH = "data/dataset_barang.csv"
df = pd.read_csv(CSV_PATH)
rng = random.Random(42)  # Seed tetap agar hasilnya konsisten

# 1. Daftar warna realistis KHUSUS berdasarkan kata kunci nama barang (prioritas utama)
WARNA_SPESIFIK = {
    "ktp": ["biru"],
    "sim": ["putih"],
    "ktm": ["hijau", "putih"],
    "kartu mahasiswa": ["hijau", "putih"],
    "kartu tanda mahasiswa": ["hijau", "putih"],
    "macbook": ["perak", "abu-abu", "hitam"],
    "charger": ["hitam", "putih"],
    "kabel": ["hitam", "putih"],
    "cincin": ["perak", "emas", "hitam"],
    "kalung": ["perak", "emas", "hitam"],
    "gelang": ["perak", "emas", "hitam", "coklat"],
    "kacamata": ["hitam", "coklat", "emas", "perak", "abu-abu"],
    "ikat pinggang": ["hitam", "coklat", "coklat tua"],
}

# 2. Daftar warna realistis berdasarkan KATEGORI (jika tidak cocok aturan spesifik di atas)
WARNA_KATEGORI = {
    "Kartu Identitas": ["putih", "biru", "hijau"],
    "Laptop": ["hitam", "perak", "abu-abu", "biru tua"],
    "Handphone": ["hitam", "putih", "biru tua", "abu-abu", "perak", "hijau tua"],
    "Kunci": ["perak", "hitam", "emas", "abu-abu"],
    "Dompet": ["hitam", "coklat", "coklat tua", "biru dongker", "merah marun", "abu-abu", "krem"],
    "Tas": ["hitam", "abu-abu", "biru dongker", "coklat", "hijau tua", "krem", "merah marun"],
    "Aksesori": ["hitam", "coklat", "perak", "emas", "biru dongker", "abu-abu", "putih"],
    "Alat Tulis": ["hitam", "biru", "putih", "abu-abu", "merah", "hijau", "biru dongker", "kuning"],
    "Barang Lainnya": ["hitam", "putih", "abu-abu", "biru dongker", "biru", "merah marun", "hijau tua", "perak"],
}

def warna_valid_untuk(item_name: str, category: str) -> list:
    nama_lower = str(item_name).lower()
    for kata_kunci, daftar_warna in WARNA_SPESIFIK.items():
        if kata_kunci in nama_lower:
            return daftar_warna
    return WARNA_KATEGORI.get(category, ["hitam", "putih", "abu-abu", "biru"])

# Menyimpan warna per match_group agar pasangan lost & found tetap sama warnanya
warna_per_grup = {}
jumlah_diubah = 0

for idx, row in df.iterrows():
    warna_lama = str(row["color"]).strip()
    daftar_valid = warna_valid_untuk(row["item_name"], row["category"])
    grup = int(row["match_group"])

    # Jika warna lama sudah realistis, tidak perlu diubah
    if warna_lama.lower() in daftar_valid:
        if grup > 0 and grup not in warna_per_grup:
            warna_per_grup[grup] = warna_lama.lower()
        continue

    # Pilih warna baru (samakan jika satu match_group)
    if grup > 0 and grup in warna_per_grup and warna_per_grup[grup] in daftar_valid:
        warna_baru = warna_per_grup[grup]
    else:
        warna_baru = rng.choice(daftar_valid)
        if grup > 0:
            warna_per_grup[grup] = warna_baru

    # Update kolom color & sinkronkan kata warna di dalam description
    df.at[idx, "color"] = warna_baru
    desc_lama = str(row["description"])
    desc_baru = re.sub(
        r"\b" + re.escape(warna_lama) + r"\b",
        warna_baru,
        desc_lama,
        flags=re.IGNORECASE
    )
    df.at[idx, "description"] = desc_baru
    jumlah_diubah += 1

df.to_csv(CSV_PATH, index=False)
print(f"Selesai! {jumlah_diubah} baris warna tidak realistis berhasil dirapikan.")