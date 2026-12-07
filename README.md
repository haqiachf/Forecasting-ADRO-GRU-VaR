# Dashboard Peramalan ADRO dan Risiko

Aplikasi Flask untuk menampilkan evaluasi GRU dengan rasio train/test tetap **90:10**, menampilkan prediksi harga ADRO hingga lima hari perdagangan, dan menghitung Value at Risk (VaR) dari harga aktual dan prediksi. Data penelitian dan artefak model dibaca dari folder hasil Colab. Data terbaru yang dimasukkan untuk prediksi tidak mengganti data penelitian.

## Struktur folder

Letakkan folder output berikut sejajar dengan `app.py`.

```text
adro-gru-var-dashboard\
├── app.py
├── templates\index.html
├── static\style.css
└── adro_gru_haqi_90_10_outputs\
    ├── data\
    │   ├── adro_usdidr.csv
    │   ├── best_model_summary.csv
    │   └── diebold_mariano_summary.csv
    ├── deployment\
    │   ├── input_a\
    │   │   ├── model.keras
    │   │   ├── input_scaler.joblib
    │   │   ├── target_scaler.joblib
    │   │   └── deployment_config.json
    │   └── input_b\  (empat berkas yang sama untuk Model B)
    └── predictions\
        ├── A_T5_U128_RMSPROP_B64_predictions.csv
        └── B_T5_U128_RMSPROP_B64_predictions.csv
```

Untuk pilihan 2–5 hari, letakkan arsip `five_step_recursive_forecast.csv` di `adro_gru_experiment_20261113_outputs/predictions/`. Dashboard membaca baris 90:10 untuk Model A dan B.

Folder hasil eksperimen diabaikan Git. Salin folder tersebut ke direktori proyek setelah clone atau pull.

## Menjalankan aplikasi

Jalankan PowerShell dari folder proyek:

```powershell
cd "D:\Web GRUVAR\adro-gru-var-dashboard"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Buka `http://127.0.0.1:5000`. Aktifkan `.venv` sebelum memasang dependensi atau menjalankan Flask. TensorFlow diperlukan untuk membuat prediksi.

## Konfigurasi dan fitur

Rasio eksperimen utama adalah 90:10. Model A (`A_T5_U128_RMSPROP_B64`) menggunakan `ADRO_Close`. Model B (`B_T5_U128_RMSPROP_B64`) menggunakan `ADRO_Close` dan `USDIDR_Close`. Tab **Dashboard** menampilkan MSE, RMSE, MAPE, grafik aktual vs prediksi, serta uji Diebold–Mariano.

Grafik dan ringkasan training loss dan validation loss disalin dari keluaran sel **Training Loss dan Validation Loss** di `adro-gru-haqi-90-10-dm-evaluation-revised.ipynb`. Analisis tersebut melatih kedua konfigurasi dengan pemisahan kronologis 80:20 dari bagian data latih. Ringkasan tersimpan di `data/validation_loss_summary.csv` dengan presisi enam desimal sesuai keluaran notebook. Grafik tersimpan di `static/validation-loss-a.png` dan `static/validation-loss-b.png`.

Di tab **Simulasi investasi**, pilih periode 1–5 hari dan masukkan modal awal, lalu klik **Hitung estimasi**. Setiap model menampilkan estimasi untung atau rugi (modal awal dikalikan return prediksi akhir periode), estimasi nilai akhir (modal awal ditambah untung atau rugi), rincian prediksi harga, dan VaR. Estimasi dihitung sebelum biaya transaksi dan pajak. VaR memakai horizon yang sama dengan prediksi. Untuk horizon `h`, aplikasi menghitung return historis `(harga_t - harga_t-h) / harga_t-h` di dalam data uji. Aplikasi menambahkan satu return per model dari harga aktual terakhir hingga harga prediksi `t+h`. Horizon satu hari mengikuti metode notebook revisi. VaR 95% dalam rupiah memakai `nilai investasi × max(0, -persentil ke-5)`. Untuk data penelitian bawaan, tanggal prediksi tetap mengikuti pendekatan estimasi hari kerja notebook. Untuk input manual, CSV/XLSX, dan Yahoo Finance, tanggal prediksi mengikuti jadwal bursa IDX 2026–2027 di `idx_calendar.py`. Tambahkan atau perbarui daftar libur jika IDX menerbitkan kalender baru atau revisi. Jika horizon keluar dari cakupan kalender, aplikasi menampilkan pesan, bukan menebak tanggal.

Tab **Simulasi investasi** menampilkan hasil Model A dan B untuk semua sumber data. Pilih **Data penelitian**, **Data terbaru Yahoo Finance**, **Unggah CSV / XLSX**, atau **Isi manual**. Berkas CSV/XLSX dan input manual harus menyertakan tanggal, harga penutupan ADRO, dan kurs USD/IDR. Jika berkas berisi lebih banyak baris dari yang diminta, sistem memakai observasi terbaru. CSV memakai tanggal `YYYY-MM-DD`, pemisah koma, dan titik desimal. Gunakan berkas contoh CSV atau XLSX di folder `examples/` untuk pengujian.

Yahoo Finance mengisi tabel dari penutupan ADRO dan USD/IDR setelah tanggal terakhir dataset penelitian. Aplikasi mengambil `Close` tanpa penyesuaian. Jika data belum tersedia, isi tabel atau unggah CSV. Periksa tabel sebelum menjalankan prediksi.

Untuk horizon lebih dari satu hari, prediksi dari data masukan dihitung secara rekursif. Model memakai harga prediksi hari sebelumnya sebagai masukan. Untuk Model B, kurs USD/IDR tetap pada nilai terakhir di tabel masukan. Return prediksi dihitung dari harga ADRO aktual terakhir hingga harga prediksi akhir horizon. VaR menggabungkan return ini dengan return historis data uji sepanjang horizon yang sama.

## Catatan

- Aplikasi menggunakan model terlatih dan tidak melatih ulang GRU.
- Model A memakai harga ADRO sebagai fitur; model B memakai harga ADRO dan USD/IDR untuk memprediksi harga ADRO. Aplikasi tidak meramalkan nilai tukar USD/IDR.
- VaR adalah estimasi berbasis return historis, bukan jaminan kerugian maksimum atau rekomendasi investasi.
