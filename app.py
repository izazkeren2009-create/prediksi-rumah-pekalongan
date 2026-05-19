import numpy as np
from sklearn.linear_model import LinearRegression

# 1. MENYIAPKAN DATA LATIH (Contoh simulasi rumah di Pekalongan)
# Format data di dalam kurung siku: [Luas Tanah, Luas Bangunan, Jumlah Kamar]
X = np.array([
    [60, 36, 2],   # Rumah tipe 36/60 (Harga kisaran 300 Juta)
    [72, 45, 2],   # Rumah tipe 45/72 (Harga kisaran 380 Juta)
    [90, 60, 3],   # Rumah agak besar (Harga kisaran 520 Juta)
    [120, 80, 3],  # Rumah luas (Harga kisaran 750 Juta)
    [150, 100, 4]  # Rumah besar 2 lantai (Harga kisaran 980 Juta)
])

# Harga asli rumah pasangannya (dalam Juta Rupiah)
y = np.array([300, 380, 520, 750, 980])

# 2. MELATIH OTAK AI
model_pekalongan = LinearRegression()
model_pekalongan.fit(X, y)

# 3. MEMASUKKAN DATA RUMAH BARU YANG MAU DITEBAK
# Misal kamu nemu rumah dijual di daerah Pekalongan Barat:
# Spesifikasinya: Luas Tanah 100m², Luas Bangunan 70m², Kamar Tidur 3
rumah_baru = np.array([[100, 70, 3]])

# AI mulai menebak
prediksi_harga = model_pekalongan.predict(rumah_baru)

# 4. MENAMPILKAN HASIL
print("=================== PREDIKSI HARGA AI ===================")
print(f"Spesifikasi Rumah: LT {rumah_baru[0][0]}m², LB {rumah_baru[0][1]}m², {rumah_baru[0][2]} Kamar")
print(f"Prediksi Harga di Pekalongan: Rp {prediksi_harga[0]:.0f} Juta")
print("=========================================================")