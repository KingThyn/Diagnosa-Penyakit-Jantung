import os
import joblib
import pandas as pd
# 1. KUNCI LOKASI FOLDER SPESIFIK (Mencegah FileNotFoundError)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
path_scaler = os.path.join(BASE_DIR, 'timbangan_skala.joblib')
path_model = os.path.join(BASE_DIR, 'otak_ai_jantung.joblib')

# 2. MEMUAT ARTIFAK AI DARI DISK KE RAM
scaler = joblib.load(path_scaler)
model = joblib.load(path_model)

# 3. INPUT DATA REKAM MEDIS PASIEN BARU (13 FITUR RAW)
pasien_baru = pd.DataFrame([{
    'age': 67,         # Usia
    'sex': 1,          # Jenis Kelamin (1 = Pria)
    'cp': 0,           # Tipe Nyeri Dada (Typical Angina)
    'trestbps': 160,   # Tekanan Darah Istirahat
    'chol': 286,       # Kolesterol Serum
    'fbs': 1,          # Gula Darah Puasa > 120 mg/dl
    'restecg': 2,      # EKG Istirahat Abnormal
    'thalach': 108,    # Detak Jantung Maksimum
    'exang': 1,        # Angina Induksi Olahraga
    'oldpeak': 3.5,    # Depresi ST
    'slope': 2,        # Kemiringan Segmen ST
    'ca': 3,           # Pembuluh Darah Tersumbat (Fluoroskopi)
    'thal': 2          # Kelainan Thalassemia
}])

# 4. PENYETARAAN SKALA (Menjaga nama kolom agar tidak memicu UserWarning)
pasien_scaled = pd.DataFrame(scaler.transform(pasien_baru), columns=pasien_baru.columns)

# 5. KALKULASI RISIKO & PENETAPAN AMBANG BATAS MEDIS KUSTOM
probabilitas = model.predict_proba(pasien_scaled)
skor_risiko = probabilitas[0][1]  # Peluang Sakit Jantung (Kelas 1)
AMBANG_BATAS_RISIKO = 0.40        # Threshold sensitif (40%) untuk mencegah False Negative

# 6. KELUARAN DIAGNOSIS UNTUK CLIENT / USER
print("=== HASIL DIAGNOSIS ENGINE AI (TAHAP 6) ===")
print(f"Skor Risiko Pasien   : {skor_risiko * 100:.2f}%")
print(f"Ambang Batas Alert   : {AMBANG_BATAS_RISIKO * 100:.2f}%\n")

if skor_risiko >= AMBANG_BATAS_RISIKO:
    print("STATUS : [ALERT] TERINDIKASI RISIKO PENYAKIT JANTUNG")
    print("REKOMENDASI: Segera jadwalkan pemeriksaan laboratorium dan EKG rujukan.")
else:
    print("STATUS : [SAFE] KONDISI JANTUNG STABIL")
    print("REKOMENDASI: Pertahankan pola hidup sehat dan kontrol rutin.")