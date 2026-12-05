# Tutorial Kaggle (berjalan paralel dengan Colab)

Notebook Kaggle ada di folder `kaggle/` (`K01_yolov8_seg.ipynb` ... `K09_mask2former.ipynb`). Kode, protokol,
dan split **sama persis** dengan versi Colab, sehingga hasil kedua platform bisa digabung di notebook 10.

Kelebihan Kaggle:
- **GPU T4 x2**: notebook menjalankan satu proses training per GPU, jadi 2 run berjalan sekaligus.
- **Save & Run All (Commit)**: notebook tetap berjalan di server walau browser ditutup (maks 12 jam per sesi).
- Kuota GPU gratis per minggu per akun. Cek sisa kuota di profil Kaggle.

## Syarat

- Notebook `00_persiapan_data.ipynb` sudah dijalankan di Colab, sehingga ada `data/jambuin_data.zip` di Drive.
  Split hanya dibuat **sekali**, di Colab. Kaggle memakai file split yang sama.
- Akun Kaggle dengan nomor HP terverifikasi. Tanpa itu, GPU dan Internet tidak bisa dinyalakan.

## Langkah 1 · Buat paket unggahan (sekali)

1. Di Colab, buka `00_persiapan_data.ipynb` dan jalankan sel 1-3, lalu sel **"Buat paket unggahan Kaggle"**.
   Jangan jalankan ulang sel `prepare_data`.
2. Di Drive akan muncul `JambuIn_Benchmark/kaggle_bundle.zip` (isi: folder `code/` + `jambuin_data.zip`). Unduh file ini.

## Langkah 2 · Unggah sebagai Kaggle Dataset (sekali per akun)

1. Buka https://www.kaggle.com/datasets → **New Dataset**.
2. Unggah `kaggle_bundle.zip`, beri nama misalnya `jambuin-bundle`, pilih **Private**, lalu **Create**.
   Kaggle biasanya mengekstrak zip secara otomatis. Kode bisa membaca kedua bentuk (zip maupun hasil ekstrak).
3. Untuk akun Kaggle lain: bagikan dataset ini (Settings → Sharing → tambahkan akun), atau unggah ulang.

Bila kode di repo diperbarui, buat paket baru, lalu di halaman dataset pilih **New Version**.

## Langkah 3 · Buat notebook

1. Buka https://www.kaggle.com/code → **New Notebook**.
2. **File → Import Notebook**, lalu unggah salah satu file dari folder `kaggle/`, misalnya `K07_segformer.ipynb`.
3. Panel kanan:
   - **Add Input → Datasets → Your Datasets → `jambuin-bundle`**
   - **Settings → Accelerator → GPU T4 x2**
   - **Settings → Internet → On**

## Langkah 4 · Uji cepat (interaktif)

1. Di sel 4, ubah `SMOKE_TEST = True`.
2. Klik **Run All**. Dalam beberapa menit harus muncul `[gpu0] OK ...` dan `[gpu1] ...` tanpa error.
3. Kembalikan ke `SMOKE_TEST = False`.

## Langkah 5 · Jalankan sungguhan di latar belakang

1. Klik **Save Version** (kanan atas) → pilih **Save & Run All (Commit)** → **Save**.
2. Notebook berjalan di server sampai selesai atau sekitar 11 jam (`TIME_BUDGET_H`). Browser boleh ditutup.
3. Pantau progres dari halaman notebook → **Versions** → versi yang sedang berjalan → **Logs**.
   Baris `OK ...` berarti satu run selesai.

## Langkah 6 · Lanjutkan sesi berikutnya

Satu sesi maksimal 12 jam. Untuk melanjutkan:
1. Buka notebook → **Edit**.
2. **Add Input → Notebook Output Files** (atau **Your Work**) → pilih notebook ini sendiri (versi terakhir).
3. **Save Version → Save & Run All** lagi. Hasil versi sebelumnya otomatis diimpor, dan run yang sudah selesai dilewati.

## Langkah 7 · Pindahkan hasil ke Drive dan analisis

1. Halaman notebook → versi terakhir → tab **Output** → unduh `hasil_kaggle_*.zip`.
2. Unggah ke Drive: `JambuIn_Benchmark/hasil_kaggle/` (buat foldernya bila belum ada).
3. Jalankan `10_analisis_hasil.ipynb` di Colab. Sel pertama otomatis menggabungkan semua zip di `hasil_kaggle/`.
   Run yang sama tidak dihitung dua kali.

## Membagi kerja antara Colab dan Kaggle

Colab dan Kaggle **tidak berbagi file kunci**, jadi bagi tugas secara eksplisit. Sebaiknya bagi **per model**,
bukan per seed, agar semua run satu model berjalan di GPU dan versi pustaka yang sama. Contoh:

| Platform | Notebook | Alasan |
| --- | --- | --- |
| Colab A100 | `09` Mask2Former, `04` Mask R-CNN | Paling berat, butuh memori besar |
| Kaggle akun 1 (T4 x2) | `K01`, `K02`, `K03` (YOLO) | 6 konfigurasi ringan, 2 run paralel |
| Kaggle akun 2 (T4 x2) | `K05`-`K08` (semantic) | 4 model ringan |

Di dalam satu akun Kaggle, kedua GPU berbagi folder yang sama, jadi pembagian run di antara keduanya otomatis.

## Catatan

- **Latency.** Run di Kaggle tercatat dengan GPU T4, run di Colab dengan A100. Notebook 10 memisahkan tabel
  efisiensi per GPU. Untuk tabel final, latency semua model sebaiknya diukur ulang di satu GPU yang sama.
- **Mask2Former di T4** memakai batch 4 x akumulasi 2 (batch efektif tetap 8) dan lambat (sekitar 25-50 menit/run).
  Lebih cocok dijalankan di A100.
- Kuota GPU mingguan, batas sesi, dan jumlah sesi paralel ditentukan Kaggle dan bisa berubah. Cek di halaman
  akun Kaggle.
- Kalau sesi mati sebelum ekspor, run yang sudah selesai tetap tersimpan sebagai JSON di
  `/kaggle/working/JambuIn_Benchmark/results/` dan ikut di Output versi tersebut.
