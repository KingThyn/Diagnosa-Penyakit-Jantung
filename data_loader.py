#pengambilan data (data acquisition)
from ucimlrepo import fetch_ucirepo #baris ini untuk mmeberitahu python kita akan ambil data dari ucimlrepo dari menggunakan fungsi fetch_ucirepo/fungsi untuk mengambil dataset
import pandas as pd #meminta python untuk memuat library pandas kegunaan as untuk membuat nama panggian pd itu singkatan dari pandas agar bisa mempersingkat pemanggilan jika library tersbut banyak di panggil
heart_disease = fetch_ucirepo(id=45) #Pustaka ucimlrepo melakukan HTTP Request ke repositori UCI, mendownload dataset Heart Disease (ID 45), lalu menyimpannya dalam struktur objek Python Dictionary/Dot-dict.
X = heart_disease.data.features #Mengambil komponen tabel fitur mentah. Di RAM, X bertipe pandas.core.frame.DataFrame.
y = heart_disease.data.targets
y = (y > 0).astype(int) #(y > 0)melakukan evaluasi kondisi logika boolean per elemen. Angka 0 menjadi False, sedangkan angka 1, 2, 3, 4 menjadi True.|melakukan evaluasi kondisi logika boolean per elemen. Angka 0 menjadi False, sedangkan angka 1, 2, 3, 4 menjadi True.
print("=== INSPEKSI MEMORI TAHAP 1 ===")
print(f"Bentuk Matriks X (Fitur)  : {X.shape} -> (303 Baris Pasien, 13 Fitur Medis)")
print(f"Bentuk Vektor y  (Target) : {y.shape} -> (303 Baris Diagnosis)")
print(f"Tipe Data X               : {type(X)}")
print(f"Tipe Data y               : {type(y)}")

#preproses data dab feature scaling 
import pandas as pd
from sklearn.preprocessing import StandardScaler
#baris ini untuk memrisak jumlah sel kosong (NaN) perkolom
print('=== 1. DETEKSI DATA KOSONG (MISSING VALUES) ===')
print(X.isnull().sum()) #x.isnull() memeriksa sel tabel satu per satu dan mengembalikan matriks Boolean(303 x 13)
                        #berisikan true jika sel kosong dan false jika terisi.|.sum() menjumlahkan true perkolom untuk mengidentifikasi kolom mana saja yang bolong
#disini digunakan untuk mengisi sel kosong dengan nilai median per kolom
X = X.fillna(X.median()) #X.median() mengaltikulasi titik tengah statistik tiap kolom|fillna() menggantikan sel NaN dengan nilai median tersebut
#baris ini untuk menginialisasi objek StandardScaler
scaler = StandardScaler() #ngebuat instance objek scaler di RAM.objek ini disiapkan untuk menyimpan variabel statistik internal
#untuk menghitung statistik mean/std sekaligus menstraformasikan X
X_scaled_array = scaler.fit_transform(X) #.fit(X): untuk membaca matriks X,menghitung rata rata (miu) dan standar deviasi (sigma) untuk 13 kolom,
                                         #lalu menyimpannya di atribut internal scaler.mean_ dan scaler.scaler_|.transform(X):menerapkan rumus z = chi - miu per sigma pada setiap sel
                                         #efek samping tipe data: output berupa numpy ndarray,sehingga header nama kolom (age,chol,dll.) dilepas sementara oleh Scikit-learn
#mengbungkus kembali Numpy array menjadi pandas dataframe
X_scaled = pd.DataFrame(X_scaled_array, columns=X.columns) #Mengembalikan struktur array mentah tersebut menjadi Pandas DataFrame bertajuk dengan memasangkan kembali daftar nama kolom asli dari X.columns
print("\n=== 2. HASIL SCALING (5 BARIS PERTAMA) ===")
print(X_scaled.head()) #Lupa Membungkus Kembali ke DataFrame:Menggunakan X_scaled_array secara langsung tanpa pd.DataFrame(). Akibatnya, pada tahap analisis selanjutnya kamu kehilangan metadata nama kolom.Meng-scale Variabel Target ($y$):Menjalankan scaler.fit_transform(y). Target $y$ dilarang keras di-scale, karena $y$ memuat label diagnosis biner ($0$ atau $1$). Jika $y$ di-scale, nilainya akan bergeser menjadi desimal acak dan merusak makna vonis medis.

#pembagian data (train-test split)
from sklearn.model_selection import train_test_split #di baris ini kita akan mengambil alat dengan librarry sklearn dan dengan model_selection lalu kita akan menggunakna train_split_test fungsi ini untuk memabgi dataset menjadi data training dan testing
#kode ini untuk mengatur pemotongan data dengan porsi yg sudah ditetapkan yaitu train: 80% dan test: 20%
X_train, X_test, y_train, y_test = train_test_split( #Kode ini digunakan untuk membagi data menjadi data latihan (training) dan data ujian (testing).
  X_scaled,                                          #
  y,                                                 #
  test_size=0.2, #untuk menentukan porsi data uji yg di tentukan yaitu 20% (0.2 * 303 = 61 baris) jadi nanti otomatis sisanya 80% sisanya (242baris) dialokasikan sebagai data latih
  random_state=42, #mengunci pengacak (random seed) fungsinya agar urutan baris pasien yg terpilih ke data latih dan data uji selalu konsisten setiap kali file python dijalankan ulang kegunaan di acak untuk menyetarakan data agar sama rata
  stratify=y #ini sangat penting di medis prameter ini untuk menjamin kal;o persentase pasien sehat (0) dan saklit (1) di dala y_train dan y_test persis seimbang dengan rasio dataset aslinya (y) mencegah ketimpangan data (class imbalance)
)
# Menampilkan dimensi hasil pemotongan data di RAM
print("\n=== INSPEKSI MEMORI TAHAP 3 ===")
print(f"X_train (Fitur Latih) : {X_train.shape[0]} baris, {X_train.shape[1]} kolom")
print(f"X_test  (Fitur Ujian) : {X_test.shape[0]} baris, {X_test.shape[1]} kolom")
print(f"y_train (Target Latih): {y_train.shape[0]} baris")
print(f"y_test  (Target Ujian): {y_test.shape[0]} baris")

#pembuatan dan pelatihan model (model training)
from sklearn.linear_model import LogisticRegression #ambil LogisticRegression dari ruangan linear_model di dalam Scikit-learn. sklearn.linear_model ini adalah lokasi atau model tempat fungsi/class tersebut berada ambil LogisticRegression agar bisa digunakan dalam kode kita
from sklearn.ensemble import RandomForestClassifier
#Inisialisasi (Membuat Objek Model Kosong)
model_logreg = LogisticRegression(random_state=42) #menginisialisasi instance class kosong di RAM di titik ini model belum memilikik pengetahuan apapun tentang data medis pasien
model_rf = RandomForestClassifier(n_estimators=100, random_state=42) #
#melatih model dengan data latih (.fit) pehatian hanya pakai x_train dany_train
model_logreg.fit(X_train, y_train.values.ravel()) #Instruksi Utama! Perintah .fit() membaca 242 baris X_train dan mencocokkannya dengan kunci jawaban y_train.
model_rf.fit(X_train, y_train.values.ravel())
print("\n=== INSPEKSI MEMORI TAHAP 4 ===")
print("1. model_logreg : Berhasil dilatih (State bobot tersimpan di RAM)")
print("2. model_rf     : Berhasil dilatih (100 Decision Trees tersimpan di RAM)")

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
#AI menebak hasil ujian (X_test)
y_pred_logreg = model_logreg.predict(X_test)
y_pred_rf = model_rf.predict(X_test)
print("\n=== EVALUASI MODEL A: LOGISTIC REGRESSION ===")
print(f"Skor Akurasi : {accuracy_score(y_test, y_pred_logreg) * 100:.2f}%")
print("\nConfusion Matrix (TN, FP / FN, TP):")
print(confusion_matrix(y_test, y_pred_logreg))
print("\nLaporan Performa Detail:")
print(classification_report(y_test, y_pred_logreg, target_names=["Sehat", "Sakit Jantung"]))

print("\n" + "="*50)

# 3. Evaluasi Model B: Random Forest
print("\n=== EVALUASI MODEL B: RANDOM FOREST ===")
print(f"Skor Akurasi : {accuracy_score(y_test, y_pred_rf) * 100:.2f}%")
print("\nConfusion Matrix (TN, FP / FN, TP):")
print(confusion_matrix(y_test, y_pred_rf))
print("\nLaporan Performa Detail:")
print(classification_report(y_test, y_pred_rf, target_names=["Sehat", "Sakit Jantung"]))