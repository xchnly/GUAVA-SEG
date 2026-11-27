# Tutorial menjalankan JambuIn Benchmark di Google Colab

## Langkah 1 · Unduh repo

1. Buka https://github.com/xchnly/GUAVA-SEG/tree/claude/hopeful-hypatia-uew5qg
2. Klik tombol hijau **Code → Download ZIP**.
3. Ekstrak ZIP di komputer. Nama folder hasil ekstrak biasanya panjang (`GUAVA-SEG-claude-hopeful-hypatia-uew5qg`).
   **Ganti namanya menjadi `JambuIn_Benchmark`.**

## Langkah 2 · Unggah ke Google Drive

1. Buka https://drive.google.com, lalu masuk ke **Drive Saya**.
2. Seret folder `JambuIn_Benchmark` ke Drive Saya, atau pakai **Baru → Upload folder**.
3. Pastikan strukturnya seperti ini, dengan folder langsung di Drive Saya dan bukan di dalam folder lain:

```
Drive Saya/
  JambuIn_Benchmark/
    00_persiapan_data.ipynb
    01_yolov8_seg.ipynb ... 10_analisis_hasil.ipynb
    code/   (6 file .py)
    data/   (dataset_guava-primer.ndjson, dataset_guava-sekunder.ndjson)
```

Kalau folder disimpan di tempat lain, ubah baris `ROOT = '/content/drive/MyDrive/JambuIn_Benchmark'`
di sel pertama setiap notebook.

## Langkah 3 · Notebook 00: siapkan data (sekali saja, sebelum 4 Des 2026)

1. Di Drive, klik kanan `00_persiapan_data.ipynb` → **Buka dengan → Google Colaboratory**.
   Kalau Colab belum ada di menu, pilih **Hubungkan aplikasi lainnya**, cari "Colaboratory", lalu pasang.
2. Notebook ini tidak butuh GPU.
3. Klik **Runtime → Run all** (Ctrl+F9).
4. Saat muncul jendela izin Google Drive, pilih akunmu dan klik **Izinkan**.
5. Tunggu sekitar 5-15 menit. Pastikan output berikut muncul:
   - `Cek split OK: tidak ada kebocoran id/grup ...`
   - Gambar `cek_duplikat.jpg`. Periksa sekilas: pasangan yang ditampilkan memang harus foto yang mirip.
   - Tabel ringkasan split dan 6 contoh gambar dengan mask (hijau = sehat, merah = tidak sehat).
6. Di Drive, folder `data/` sekarang berisi `jambuin_data.zip`, `original_images.zip`, `meta.json`, dan `splits.json`.

Kalau unduhan gagal di tengah jalan, jalankan ulang sel unduh. Gambar yang sudah terunduh tidak diunduh lagi.
**Setelah training dimulai, jangan jalankan notebook 00 lagi**, karena split akan berubah.

## Langkah 4 · Uji cepat satu notebook model

1. Buka `07_segformer.ipynb` dengan Colab. Notebook ini paling ringan untuk uji.
2. Klik **Runtime → Change runtime type → T4 GPU → Save**.
3. Di sel 4, ubah `SMOKE_TEST = False` menjadi `SMOKE_TEST = True`.
4. Klik **Runtime → Run all**, lalu izinkan akses Drive lagi.
5. Dalam beberapa menit harus muncul baris `OK segformer_b0_gabungan_s10_f0: mIoU=...`.
   Nilainya masih rendah karena baru 1 epoch. Yang penting tidak ada error.
6. Kembalikan ke `SMOKE_TEST = False`.

## Langkah 5 · Training sungguhan

1. Buka notebook model (01-09), set runtime GPU, lalu **Run all**.
2. Saran urutan: mulai dengan `SEEDS = [10]` di sel 4 untuk semua notebook. Dengan itu, hasil 5-fold
   setiap model sudah lengkap. Setelah semuanya selesai, ganti menjadi `SEEDS = [20, 30, 40, 50]`.
3. Biarkan tab browser tetap terbuka. Colab gratis memutus sesi bila tab lama tidak aktif,
   dan sesi paling lama sekitar 12 jam.
4. **Bila terputus:** buka lagi notebooknya, lalu **Runtime → Run all**.
   Run yang sudah selesai dilewati (`... sudah selesai, sisa ...`). Run yang terpotong di tengah diulang dari awal.
5. Pantau progres di sel 6. Bisa juga dengan melihat folder `results/<model>/<dataset>/` di Drive:
   satu file `.json` berarti satu run selesai.

Perkiraan waktu per run di T4: YOLO 5-15 menit, semantic 5-12 menit, Mask R-CNN 15-35 menit,
Mask2Former 25-50 menit.

## Langkah 6 · (Opsional) Beberapa akun Colab

1. Di akun utama, klik kanan folder `JambuIn_Benchmark` → **Bagikan**, lalu tambahkan akun lain sebagai **Editor**.
2. Di akun lain, buka **Dibagikan dengan saya**, klik kanan folder → **Atur → Tambahkan pintasan → Drive Saya**.
3. Bagi tugas lewat sel 4 supaya tidak tumpang tindih. Contoh: akun A menjalankan notebook YOLO,
   akun B menjalankan Mask2Former `SEEDS=[10,20,30]`, akun C menjalankan Mask2Former `SEEDS=[40,50]`.
4. Notebook 00 hanya dijalankan di akun utama.

## Langkah 7 · Analisis

1. Buka `10_analisis_hasil.ipynb` (tanpa GPU), lalu **Run all**.
2. Notebook ini bisa dijalankan kapan saja. Tabelnya memakai run yang sudah selesai.
3. Hasil tersimpan di `analysis/`: `hasil_benchmark.xlsx`, `semua_run.csv`, `box_mIoU.png`, dan `pareto_*.png`.

## Masalah yang sering muncul

| Pesan / gejala | Penyebab dan solusi |
| --- | --- |
| `Folder kode tidak ditemukan` | Folder bukan di `Drive Saya/JambuIn_Benchmark`, atau `code/` belum terunggah. Perbaiki lokasi folder atau ubah `ROOT`. |
| `jambuin_data.zip tidak ada` | Notebook 00 belum dijalankan sampai selesai. |
| `lewati ...: sedang dikerjakan sesi lain` padahal tidak ada sesi lain | Ada sesi yang terputus dan meninggalkan file kunci. Hapus file `.lock` di `results/<model>/<dataset>/`, lalu jalankan lagi. |
| Ada file `.error.txt` di folder results | Run itu gagal. Buka file tersebut untuk melihat pesan errornya. Run akan dicoba lagi saat notebook dijalankan ulang. |
| `CUDA out of memory` | Terutama pada Mask2Former dan Mask R-CNN di T4. Restart runtime lalu jalankan lagi. Bila masih gagal, pakai GPU L4/A100. Batch efektif tetap 8 karena memakai akumulasi gradien. |
| SegNeXt gagal mengunduh bobot pretrained | Unduh `mscan_t_20230227-119e8c9f.pth` secara manual, lalu simpan sebagai `JambuIn_Benchmark/pretrained/mscan_t.pth`. |
| `You cannot currently connect to a GPU` | Kuota GPU gratis habis. Tunggu beberapa jam, atau pakai Colab Pro / compute units. |
