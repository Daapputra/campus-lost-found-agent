import re
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# Inisialisasi Sastrawi sekali agar proses nya cepat
stemmer_factory = StemmerFactory()
stemmer = stemmer_factory.create_stemmer()

stopword_factory = StopWordRemoverFactory()
stop_word = set(stopword_factory.get_stop_words())

# menambahkan kata umum laporan yang kurang bermakna secara kategori
custom_stopwords = {"yang", "di", "ke", "dari", "ada", "saya", "ini", "itu", "tolong", "siapa", "mohon", "infonya", "ya", "min"}
stop_words = set(stopword_factory.get_stop_words())

def clean_text(text: str, use_stemming: bool = True) -> str:
    """
    Pipeline pre-processing teks bahasa Indonesia:
    1. Case folding (huruf kecil)
    2. Hapus karakter non-huruf & spasi berlebih
    3. Stopword removal
    4. Stemming Sastrawi (opsional)
    """

    if not isinstance(text, str):
        return ""

    # Case folding    
    text = text.lower()

    # Hapus angka dan tanda baca
    text = re.sub(r'[^a-z\s]', '', text).strip()

    # Tokenisasi sederhana & Stopword removal
    tokens = [word for word in text.split() if word not in stop_words and len(word) > 1]

    # Stemming (mengubah kata berimbuhan ke kata dasar)
    if use_stemming:
        tokens = [stemmer.stem(word) for word in tokens]

    return " ".join(tokens)

if __name__ == "__main__":
    contoh = "Siapa yang menemukan dompet panjang biru di Toilet Lantai 2 Gedung FST? berisi KTM dan kartu ATM BCA"
    print("Teks Asli :", contoh)
    print("Hasil Clean:", clean_text(contoh))
