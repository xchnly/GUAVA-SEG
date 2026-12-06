# JambuIn Benchmark: 9 arsitektur segmentasi x 3 dataset x 5 seed x 5 fold

Notebook Google Colab untuk membandingkan model segmentasi buah jambu secara adil (fair):
semua model memakai **data, split, ukuran input 640, jumlah epoch, batch efektif, dan cara evaluasi yang sama**.

| Family | Notebook | Model (key) | Jenis |
| --- | --- | --- | --- |
| YOLO | `01_yolov8_seg.ipynb` | YOLOv8n-seg, YOLOv8s-seg (`yolov8n`, `yolov8s`) | instance |
| YOLO | `02_yolo11_seg.ipynb` | YOLO11n-seg, YOLO11s-seg (`yolo11n`, `yolo11s`) | instance |
| YOLO | `03_yolo26_seg.ipynb` | YOLO26n-seg, YOLO26s-seg (`yolo26n`, `yolo26s`) | instance |
| CNN | `04_mask_rcnn.ipynb` | Mask R-CNN ResNet50-FPN (`maskrcnn_r50`) | instance |
| CNN | `05_deeplabv3plus.ipynb` | DeepLabV3+ MobileNetV2 (`deeplabv3p_mnv2`) | semantic |
| CNN | `06_unet.ipynb` | U-Net ResNet34 (`unet_r34`) | semantic |
| Transformer | `07_segformer.ipynb` | SegFormer MiT-B0 (`segformer_b0`) | semantic |
| Transformer | `08_segnext.ipynb` | SegNeXt MSCAN-T (`segnext_t`) | semantic |
| Transformer | `09_mask2former.ipynb` | Mask2Former Swin-T (`mask2former_swint`) | instance |

Ditambah `00_persiapan_data.ipynb` (sekali di awal), `11_profil_latency.ipynb` (ukur ulang latency semua model di satu GPU, setelah training) dan `10_analisis_hasil.ipynb` (di akhir).

> **Batas waktu:** URL gambar di kedua file ndjson kedaluwarsa **4 Desember 2026, 11:30 UTC**.
> Jalankan `00_persiapan_data.ipynb` sebelum tanggal itu. Setelah itu gambar asli tersimpan di Drive
> (`data/original_images.zip`) dan URL tidak diperlukan lagi.

## Cara pakai

Tutorial langkah demi langkah: lihat [TUTORIAL.md](TUTORIAL.md) (Colab), [TUTORIAL_KAGGLE.md](TUTORIAL_KAGGLE.md) (Kaggle, folder `kaggle/`, memakai 2 GPU T4 sekaligus), dan [TUTORIAL_VAST.md](TUTORIAL_VAST.md) (GPU sewaan seperti Vast.ai, script `code/run_vast.py`, hasil dikirim langsung ke Google Drive lewat rclone). Hasil semua platform digabung di notebook 10.

Checklist `Training_Plan_JambuIn.xlsx` bisa diunggah ke Google Sheets dan diperbarui otomatis dari folder `results/` di Drive dengan Apps Script `tools/sheet_autoupdate.gs` (cara pasang ada di bagian atas file itu).

1. Unduh repo ini (Code → Download ZIP), ekstrak, lalu unggah seluruh folder ke Google Drive dengan nama
   `MyDrive/JambuIn_Benchmark`. Semua notebook, kode (`code/`), dan ndjson (`data/`) ada di folder yang sama.
2. Buka `00_persiapan_data.ipynb` dari Drive dengan Colab, lalu jalankan semua sel (CPU cukup).
3. Buka notebook `01` sampai `09` (Runtime → GPU), lalu jalankan sel 1 sampai 6. Urutannya bebas.
   - Mulai dengan `SMOKE_TEST = True` di sel 4 untuk uji 1 epoch (sekitar 2 menit), lalu kembalikan ke `False`.
   - Bila Colab terputus, jalankan ulang sel 1 sampai 5. Run yang sudah selesai dilewati otomatis.
   - Beberapa sesi Colab boleh berjalan paralel. Run yang sedang dikerjakan dikunci dengan file `.lock`.
     Kerja juga bisa dibagi lewat `SEEDS` atau `DATASETS`.
4. Setelah training selesai, jalankan `11_profil_latency.ipynb` sekali (GPU, sekitar 20 menit) agar latency
   semua model diukur di GPU yang sama (`analysis/latency_<GPU>.csv`).
5. Jalankan `10_analisis_hasil.ipynb` kapan saja (tanpa GPU). Hasilnya: tabel, uji statistik, grafik (boxplot,
   Pareto, IoU per kelas, heatmap lintas dataset, kurva training), dan `analysis/hasil_benchmark.xlsx`.

Struktur di Drive setelah berjalan:

```
JambuIn_Benchmark/
  00_persiapan_data.ipynb ... 11_profil_latency.ipynb
  code/            jambuin_common.py, models_yolo.py, models_semantic.py, models_instance.py, segnext.py, analysis.py
  data/            *.ndjson, meta.json, splits.json, jambuin_data.zip, original_images.zip, cek_duplikat.jpg
  results/<model>/<dataset>/s<seed>_f<fold>.json    <- 1 file per run (metrik semua target uji)
  weights/<model>/<dataset>/s10_f0.(pt|pth)         <- default hanya seed 10 fold 0 (hemat Drive)
  analysis/        hasil_benchmark.xlsx, semua_run.csv, grafik
```

## Protokol fairness

| Aspek | Aturan (sama untuk semua model) |
| --- | --- |
| Data | Dua sumber disatukan: primer `{0 Sehat, 1 Tidak Sehat}` dan sekunder `{0 DISEASE, 1 HEALTHY}` menjadi `0 sehat`, `1 tidak_sehat`. Peta semantic: `0 latar`, `1 sehat`, `2 tidak_sehat` (piksel tumpang tindih = tidak sehat). |
| Resolusi | Setiap gambar di-resize **sekali** ke sisi terpanjang 640 (INTER_AREA). Input model 640 x 640 (pad). Evaluasi pada resolusi yang sama untuk semua model. |
| Split ulang | Pembagian train/val dari ndjson **diabaikan**. Untuk tiap seed 10, 20, 30, 40, 50 dibuat 5 fold `StratifiedGroupKFold` (strata = sumber x label gambar). 1/8 data latih menjadi val, sehingga train ~70%, val ~10%, test ~20%. |
| Anti-kebocoran | Foto primer burst (jeda <= 10 detik) dan gambar hampir kembar (pHash, Hamming <= 6) selalu berada di fold yang sama. |
| Kombinasi dataset | Fold `gabungan` = fold `primer` ∪ fold `sekunder` untuk seed dan fold yang sama. Satu gambar selalu punya peran yang sama (train/val/test) di ketiga dataset, jadi perbandingan antardataset berpasangan. |
| Uji lintas dataset | Setiap model yang dilatih pada dataset X dievaluasi pada fold uji primer, sekunder, dan gabungan, sehingga terbentuk matriks 3 x 3. |
| Seed | Seed menentukan split **dan** inisialisasi/augmentasi training. Satu pasangan (seed, fold) memakai split yang identik untuk semua model, jadi total ada 25 pasangan berpasangan per dataset. |
| Training | 100 epoch, batch efektif 8 (akumulasi gradien bila GPU kecil), bobot pretrained publik, augmentasi hanya di data latih, bobot **epoch terakhir** (`PROTOCOL['ckpt']='last'`), tanpa early stopping. |
| Metrik bersama | mIoU (3 kelas), mIoU_fg (2 kelas buah), Dice, precision, recall per kelas, akumulasi piksel seluruh fold uji. Keluaran instance diubah ke peta piksel (skor >= 0,25). |
| Metrik instance | Mask mAP50 dan mAP50-95 dengan pycocotools pada GT yang sama untuk YOLO, Mask R-CNN, dan Mask2Former (skor >= 0,001, maks 100 deteksi). Metrik bawaan Ultralytics juga disimpan sebagai `native_*`. |
| Efisiensi | Parameter, GFLOPs (`torch` FlopCounterMode, 1x3x640x640), latency forward GPU batch 1 (median 100 iterasi setelah 20 warmup), latency end-to-end per gambar. |

Resep optimizer mengikuti praktik baku tiap arsitektur dan tercatat di setiap JSON (`extra.recipe`):

| Model | Resep |
| --- | --- |
| YOLO (6 varian) | Bawaan Ultralytics (optimizer `auto`, nbs 64, mosaic dll). Opsi `C.PROTOCOL['yolo_aug']='matched'` mematikan mosaic agar augmentasinya setara model lain. |
| DeepLabV3+, U-Net, SegFormer, SegNeXt | Satu resep sama: AdamW lr 1e-4, wd 0,01, warmup 1 epoch + poly, cross-entropy, augmentasi skala 0,5-1,5 + flip + HSV + crop 640. |
| Mask R-CNN | SGD lr 0,01 (aturan linear dari 0,02 @ batch 16), momentum 0,9, wd 1e-4, turun x0,1 pada 67% dan 89% iterasi. Augmentasi sama dengan model semantic. |
| Mask2Former | AdamW lr 1e-4 (backbone 1e-5), wd 0,05, poly 0,9, clip gradien 0,01. Augmentasi sama. |

## Beban komputasi

12 konfigurasi x 3 dataset x 5 seed x 5 fold = **900 run**. Estimasi kasar di GPU T4:

| Notebook | Run | Menit/run (T4, kira-kira) | Total |
| --- | --- | --- | --- |
| 01-03 YOLO (n + s) | 450 | 5-15 | ~60-80 jam |
| 05-08 semantic | 300 | 5-12 | ~35-50 jam |
| 04 Mask R-CNN | 75 | 15-35 | ~20-40 jam |
| 09 Mask2Former | 75 | 25-50 | ~30-60 jam |

Totalnya sekitar 150-230 jam GPU T4. L4 atau A100 kira-kira 2-4 kali lebih cepat. Saran urutan kerja:
jalankan dulu `SEEDS = [10]` untuk semua notebook (hasil 5-fold lengkap tiap model, sekitar 1/5 beban),
baru tambah seed 20 sampai 50. Notebook analisis langsung memakai run yang sudah ada.

## Catatan dan perbedaan dari dokumen justifikasi

- **SegNeXt** dibuat ulang dalam PyTorch murni (`code/segnext.py`) karena mmcv/mmseg sulit dipasang di Colab
  dengan PyTorch terbaru. Nama parameter backbone sama dengan mmseg, sehingga bobot ImageNet resmi MSCAN-T dapat
  dimuat. Jumlah parameternya 4,23 juta, sama dengan angka di Chen dkk. (2025).
- **Mask2Former** dan **SegFormer** memakai HuggingFace `transformers`. **DeepLabV3+** dan **U-Net** memakai
  `segmentation_models_pytorch`. **Mask R-CNN** memakai `torchvision`. Ini menggantikan MMDetection/MMSegmentation.
- **U-Net** memakai encoder ResNet34 pretrained ImageNet (24,4 juta parameter, mirip 24,89 juta di Chen dkk.).
- Bobot pretrained tidak seragam: model instance memakai bobot COCO lengkap, sedangkan model semantic memakai
  encoder ImageNet karena hanya itu yang tersedia publik. Sebutkan hal ini di bagian metodologi.
- Dengan 25 pasangan (5 seed x 5 fold), uji Wilcoxon bisa mencapai p < 0,05. Karena data latih antarfold
  tumpang tindih, notebook analisis juga melaporkan *corrected resampled t-test* (Nadeau & Bengio, 2003)
  dengan koreksi Holm. Uji ini lebih konservatif dan sebaiknya dijadikan acuan.
- Jangan menjalankan ulang `prepare_data` setelah training dimulai. Bila split harus diubah, hapus `results/`.

## Uji kode

Semua 12 konfigurasi sudah dijalankan end-to-end (1 epoch, bobot acak, data sintetis, CPU) untuk
memeriksa training, evaluasi, profiling, penyimpanan bobot, resume, dan notebook analisis. Pemeriksaan
metrik dengan prediksi sempurna menghasilkan mask mAP = 1,0. Notebook dibuat dari `tools/make_notebooks.py`.
