import pandas as pd
import re

# baca dataset
df = pd.read_csv("data/dataset_barang.csv")

# kamus pemetaan lokasi generik ke lokasi UIN SGD 
location_mapping = {
    "Toilet Lantai 2 Gedung A": "Toilet Lantai 2 Gedung FST",
    "Mushola Gedung C": "Mushola Gedung Fakultas Ushuluddin",
    "Gedung Kuliah Bersama": "Gedung Lecture Hall (GKB)",
    "Kantin Fakultas Teknik": "Kantin Fakultas Sains dan Teknologi (FST)",
    "Lorong Fakultas Teknik": "Lorong Gedung FST",
    "ruang baca perpustakaan": "Ruang Baca Perpustakaan Rachmat Djatnika",
    "sekitar gazebo kampus": "sekitar Gazebo Taman Cibiru",
    "Laboratorium Komputer": "Lab Komputer FST (Lab Informatika)",
    "tempat wudu masjid": "tempat wudhu Masjid Ikomah",
    "tempat parkir motor": "parkiran motor gerbang depan",
    "sekitar kantin pusat": "sekitar Kantin Ma'had",
    "Perpustakaan Pusat": "Perpustakaan Pusat Rachmat Djatnika",
    "food court kampus": "Kantin Al-Jami'ah",
    "Ruang Kelas A201": "Ruang Kelas FST 201",
    "Ruang Kelas B102": "Ruang Kelas Tarbiyah 102",
    "ruang kuliah GKB": "ruang kuliah Lecture Hall",
    "ruang lab komputer": "ruang Lab Informatika FST",
    "Lapangan Olahraga": "Lapangan Olahraga Student Center",
    "Koperasi Mahasiswa": "Kopma UIN SGD",
    "Sekretariat BEM": "Sekretariat DEMA-U",
    "Halte Bus Kampus": "Halte DAMRI Depan Kampus",
    "area auditorium": "area Aula Anwar Musaddad",
    "Gedung Rektorat": "Gedung Al-Jami'ah (Rektorat)",
    "Fakultas Ekonomi": "Fakultas Ekonomi dan Bisnis Islam (FEBI)",
    "gedung ekonomi": "Gedung FEBI",
    "Fakultas Hukum": "Fakultas Syariah dan Hukum (FSH)",
    "Fakultas MIPA": "Fakultas Sains dan Teknologi (FST)",
    "sekitar lapangan": "sekitar Lapangan Student Center",
    "Parkiran Motor": "Parkiran Motor Gerbang Depan",
    "Parkiran Mobil": "Parkiran Mobil Gedung Rektorat",
    "Lobby Gedung B": "Lobby Gedung Fakultas Tarbiyah (FTK)",
    "Gazebo Kampus": "Gazebo Taman Cibiru",
    "Ruang Seminar": "Aula Abdjan Soelaeman",
    "Masjid Kampus": "Masjid Ikomah",
    "Kantin Pusat": "Kantin Ma'had",
    "Taman Kampus": "Taman Cibiru Kampus 1",
    "sekitar taman": "sekitar Taman Cibiru",
    "area lobby B": "area Lobby FTK",
    "area kantin": "area Kantin Ma'had",
    "parkir mobil": "parkiran mobil Rektorat",
    "gedung MIPA": "Gedung FST",
    "Studio Musik": "Ruang UKM Seni & Musik (SC)",
    "perpustakaan": "Perpustakaan Rachmat Djatnika",
    "UKM Center": "Gedung Student Center (SC)",
    "Pos Satpam": "Pos Satpam Gerbang Utama",
    "Food Court": "Kantin Al-Jami'ah",
    "Lab Fisika": "Lab Fisika FST",
    "Lab Kimia": "Lab Kimia FST",
    "Auditorium": "Aula Anwar Musaddad",
    "area MIPA": "area Fakultas Saintek (FST)",
    "kantin FT": "Kantin FST",
    "parkiran": "parkiran kampus",
    "lab kom": "Lab Informatika FST",
    "kantin": "Kantin Ma'had",
    "taman": "Taman Cibiru",
    "FMIPA": "FST",
    "aula": "Aula Abdjan Soelaeman",
    "GKB": "Lecture Hall",
    "FE": "FEBI"
}

# mengurutkan dari frasa terpanjang agar penggantian tidak bertabrakan
sorted_key = sorted(location_mapping.keys(), key=len, reverse=True)
pattern = re.compile(r'\b(' + '|'.join(re.escape(k) for k in sorted_key) + r')\b', flags=re.IGNORECASE)
lower_map = {k.lower(): v for k, v in location_mapping.items()}

def localize_text(text):
    if pd.isna(text):
        return text
    return pattern.sub(lambda m: lower_map[m.group(0).lower()], str(text))

# menerapkan ke kolom location dan description
df["location"] = df["location"].apply(localize_text)
df["description"] = df["description"].apply(localize_text)

# menyimpan hasil akhir ke data/dataset_barang.csv
df.to_csv("data/dataset_barang.csv", index=False)
print(f"Sukses! {len(df)} data telah disesuaikan dengan lokasi UIN SGD Bandung -> data/dataset_barang.csv")
print(df[["report_id", "report_type", "category", "location", "description"]].head(5))
