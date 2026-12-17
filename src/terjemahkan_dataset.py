import re
import pandas as pd

CSV_PATH = "data/dataset_barang.csv"
df = pd.read_csv(CSV_PATH)

# Kamus terjemahan istilah Inggris -> Bahasa Indonesia murni
kamus_id = {
    # Nama barang & frasa khusus (frasa panjang ditaruh / diurutkan dulu)
    "portable charger": "powerbank",
    "power bank": "powerbank",
    "screen protector": "pelindung layar",
    "stainless steel": "baja tahan karat",
    "highlighter set": "set stabilo",
    "daily planner": "buku agenda harian",
    "mouse wireless": "mouse nirkabel",
    "baseball cap": "topi bisbol",
    "bucket hat": "topi bundar",
    "broken white": "putih gading",
    "biru navy": "biru dongker",
    "dark blue": "biru tua",
    "flash drive": "flashdisk",
    "flash disk": "flashdisk",
    "sling bag": "tas selempang",
    "soft case": "sarung pelindung",
    "name tag": "kartu nama",
    "key ring": "gantungan kunci",
    "id card": "kartu identitas",
    "in-ear": "earphone",
    "sunglasses": "kacamata hitam",
    "glasses": "kacamata",
    "backpack": "tas ransel",
    "totebag": "tas jinjing",
    "keychain": "gantungan kunci",
    "necklace": "kalung",
    "bracelet": "gelang",
    "pendant": "liontin",
    "highlighter": "stabilo",
    "bifold": "lipat dua",
    "background-nya": "latar belakangnya",
    "wallpaper": "gambar layar",
    "hinge-nya": "engselnya",
    "strap-nya": "talinya",
    "strap": "tali",
    "leather": "kulit",
    "zipper": "resleting",
    "lanyard": "tali kartu",
    "wireless": "nirkabel",
    "notebook": "buku catatan",
    "planner": "buku agenda",
    "mechanical": "mekanik",
    "floral": "motif bunga",
    "marble": "marmer",
    "ombre": "gradasi",
    "emblem": "logo",
    "original": "asli",
    "outdoor": "luar ruangan",
    "slim": "tipis",
    "covernya": "sampulnya",
    "cover": "sampul",
    "souvenir": "suvenir",
    "memory": "memori",
    "pencil": "pensil",
    "chain": "rantai",
    "cap": "topi",
    "hat": "topi",
    "bag": "tas",
    "brown": "coklat",
    "gold": "emas",
    "navy": "biru dongker",
    "pink": "merah muda",
    "rose": "merah mawar",
    "silver": "perak",
    "violet": "ungu",
    "berwarna warna": "berwarna",
}

# Urutkan dari frasa terpanjang agar penggantian tidak saling menimpa
sorted_keys = sorted(kamus_id.keys(), key=len, reverse=True)
pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted_keys) + r")\b", flags=re.IGNORECASE)
lower_map = {k.lower(): v for k, v in kamus_id.items()}

def ke_bahasa_indonesia(text):
    if pd.isna(text):
        return text
    return pattern.sub(lambda m: lower_map[m.group(0).lower()], str(text))

# Terapkan ke kolom nama barang, warna, dan deskripsi
for kolom in ["item_name", "color", "description"]:
    df[kolom] = df[kolom].apply(ke_bahasa_indonesia)

# Rapikan awalan "warna " yang dobel di kolom color (contoh: "warna hitam" -> "hitam")
df["color"] = df["color"].astype(str).str.replace(r"^warna\s+", "", regex=True).str.strip()

df.to_csv(CSV_PATH, index=False)
print(f"Sukses! {len(df)} baris data di {CSV_PATH} telah dibersihkan ke Bahasa Indonesia.")