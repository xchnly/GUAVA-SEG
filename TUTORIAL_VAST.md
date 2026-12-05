# Tutorial Vast.ai + Google Drive (rclone)

Script `code/run_vast.py` menjalankan training di GPU sewaan (mis. RTX 5060 Ti 16 GB) **tanpa notebook**.
Protokol, split, dan metrik sama persis dengan Colab/Kaggle. Dengan rclone:

- data (`data/jambuin_data.zip`) diambil langsung dari Google Drive,
- run yang sudah ada di Drive (dari Colab/Kaggle/sesi sebelumnya) **dilewati**,
- setiap run yang selesai dikirim ke `JambuIn_Benchmark/results/` di Drive tiap 10 menit dan di akhir,
  sehingga `10_analisis_hasil.ipynb` langsung membacanya. Tidak perlu unduh/unggah zip manual.

Default model: **Mask R-CNN, SegFormer-B0, SegNeXt-T, Mask2Former** (`maskrcnn_r50 segformer_b0 segnext_t mask2former_swint`).

Perkiraan di RTX 5060 Ti (kasar, belum diukur):

| Model | Menit/run | Seed 10 saja (15 run) | 5 seed (75 run) |
| --- | --- | --- | --- |
| Mask R-CNN | ~11 | ~3 jam | ~14 jam |
| SegFormer-B0 | ~4,5 | ~1 jam | ~6 jam |
| SegNeXt-T | ~4,5 | ~1 jam | ~6 jam |
| Mask2Former | ~17,5 | ~4,5 jam | ~22 jam |
| **Total** | | **~10 jam** | **~48 jam** |

> **Penting:** Colab/Kaggle tidak melihat file kunci (`.lock`) di Vast. Jadi keempat model ini **jangan**
> dijalankan juga di Colab/Kaggle pada waktu yang sama. Bagi per model.

---

## Langkah 0 · Siapkan Drive (sekali)

1. Notebook `00_persiapan_data.ipynb` sudah dijalankan, sehingga ada `JambuIn_Benchmark/data/jambuin_data.zip` di Drive.
2. Unggah file **`code/run_vast.py`** dari repo ini ke folder `JambuIn_Benchmark/code/` di Drive
   (bersama file `.py` lain yang sudah ada di sana).

## Langkah 1 · Sewa instance

Di https://cloud.vast.ai → **Search**:

- GPU: **RTX 5060 Ti** (1x), VRAM 16 GB
- **CPU ≥ 8 core**, RAM ≥ 32 GB (augmentasi pakai CPU; CPU lemah = GPU menganggur)
- Disk: **≥ 40 GB**
- Reliability ≥ 99%, internet download cepat
- Template: **PyTorch (Vast)** versi terbaru (**CUDA 12.8 ke atas**, wajib untuk seri RTX 50xx)
- Launch mode: **Jupyter + SSH**

Klik **Rent**, tunggu status *Running*, lalu **Open** → Jupyter → **New → Terminal**.
Semua perintah di bawah diketik di terminal itu.

## Langkah 2 · Pasang pustaka dan rclone

```bash
pip install -U segmentation-models-pytorch transformers pycocotools scikit-learn opencv-python-headless pandas
```

```bash
apt-get update && apt-get install -y unzip tmux && curl https://rclone.org/install.sh | bash
```

Cek PyTorch mengenali GPU:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

Bila CUDA di bawah 12.8 atau muncul error `no kernel image` / `sm_120`:

```bash
pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Langkah 3 · Hubungkan rclone ke Google Drive (sekali per instance)

Server Vast tidak punya browser, jadi login Google dilakukan dari **laptop** kamu.

**3a. Di laptop:**

1. Unduh rclone: https://rclone.org/downloads/ (Windows: *Intel/AMD 64 bit*), ekstrak.
2. Buka Command Prompt di folder hasil ekstrak, jalankan:
   ```bash
   rclone authorize "drive"
   ```
3. Browser terbuka → login akun Google yang punya folder `JambuIn_Benchmark` → **Allow**.
4. Di Command Prompt muncul teks panjang `{"access_token": ... }`. **Salin semuanya** (termasuk kurung kurawal).

**3b. Di terminal Vast:**

```bash
rclone config
```

Jawab berurutan:

| Pertanyaan | Jawaban |
| --- | --- |
| `n/s/q>` | `n` (new remote) |
| `name>` | `gdrive` |
| `Storage>` | `drive` (Google Drive) |
| `client_id>`, `client_secret>` | kosongkan (Enter) |
| `scope>` | `1` (full access) |
| `service_account_file>` | kosongkan |
| `Edit advanced config?` | `n` |
| `Use web browser to automatically authenticate?` | **`n`** |
| `config_token>` | tempel teks dari langkah 3a |
| `Configure this as a Shared Drive?` | `n` |
| `Keep this "gdrive" remote?` | `y`, lalu `q` |

Tes (harus muncul `code`, `data`, `results`, ...):

```bash
rclone lsd gdrive:JambuIn_Benchmark
```

Kalau folder kamu bukan di root My Drive, sesuaikan path, mis. `gdrive:Skripsi/JambuIn_Benchmark`.

> Token ini memberi akses ke Drive kamu. **Destroy** instance setelah selesai supaya token ikut terhapus.

## Langkah 4 · Ambil kode dan uji cepat

```bash
mkdir -p /workspace && cd /workspace && rclone copy gdrive:JambuIn_Benchmark/code ./code
```

```bash
python code/run_vast.py --drive gdrive:JambuIn_Benchmark --smoke
```

Uji 1 epoch (gabungan, seed 10, fold 0) untuk 4 model, sekitar 5–10 menit. Harus muncul baris `OK ...`
per model dan `hasil tersinkron` / `OK` di akhir. Hasil uji masuk `results_smoke/` (tidak dipakai analisis).

## Langkah 5 · Jalankan sungguhan (di tmux, aman bila browser ditutup)

```bash
tmux new -s jambuin
```

Pilih salah satu:

```bash
cd /workspace && python code/run_vast.py --drive gdrive:JambuIn_Benchmark --seeds 10 2>&1 | tee -a run.log
```

(seed 10 saja, ~10 jam), atau semua seed (~48 jam):

```bash
cd /workspace && python code/run_vast.py --drive gdrive:JambuIn_Benchmark 2>&1 | tee -a run.log
```

- Keluar dari tmux tanpa menghentikan training: tekan **Ctrl+B**, lepas, lalu **D**. Jupyter/browser boleh ditutup.
- Masuk lagi: buka terminal Jupyter → `tmux attach -t jambuin`.
- Lihat log tanpa masuk tmux: `tail -f /workspace/run.log`.
- Urutan kerja: seed 10 untuk keempat model dulu, baru seed 20, 30, ...

Opsi lain: `--models segformer_b0 segnext_t` (pilih model), `--folds 0 1`, `--hours 8` (berhenti memulai
run baru setelah 8 jam), `--sync-min 5` (sinkron lebih sering), `--save-weights none`.

## Langkah 6 · Pantau dan lanjutkan

- Di Drive, file `results/<model>/<dataset>/s<seed>_f<fold>.json` bertambah. Centang di `Training_Plan_JambuIn.xlsx`.
- Kalau instance mati/di-restart, atau kamu sewa instance baru: ulangi langkah 2–4, lalu jalankan perintah
  yang sama. Run yang sudah ada di Drive dilewati, run yang terputus diulang dari awal.
- Run yang error menghasilkan `....error.txt` di `results/` (ikut terkirim ke Drive) dan run berikutnya tetap jalan.

## Langkah 7 · Selesai

1. Pastikan log terakhir berisi `Mengirim hasil terakhir ke Drive ... OK`.
2. Di Vast: **Destroy** instance (Stop saja masih ditagih biaya disk).
3. Buka `10_analisis_hasil.ipynb` di Colab. Hasil Vast sudah ada di `results/` Drive, tidak perlu impor apa pun.

Cadangan tanpa rclone: di akhir script juga membuat `/workspace/hasil_vast_*.zip`. Unduh lewat Jupyter,
lalu taruh di `JambuIn_Benchmark/hasil_kaggle/` di Drive (notebook 10 menggabungkannya otomatis).

## Masalah umum

| Gejala | Solusi |
| --- | --- |
| `no kernel image is available` / peringatan `sm_120` | Pasang PyTorch cu128 (langkah 2). |
| `Remote rclone 'gdrive:' belum dikonfigurasi` | Ulangi langkah 3; nama remote harus sama dengan yang dipakai di `--drive`. |
| `Folder gdrive:JambuIn_Benchmark/data tidak ditemukan` | Cek path dengan `rclone lsd gdrive:` lalu sesuaikan. |
| `[rclone] GAGAL ... rateLimitExceeded` | Sementara dari Google; sinkron berikutnya mengulang otomatis. |
| `CUDA out of memory` di Mask2Former | Seharusnya tidak (otomatis batch 4 x akumulasi 2 di GPU < 24 GB). Pastikan tidak ada proses lain di GPU (`nvidia-smi`). |
| GPU utilisasi rendah (`nvidia-smi` < 60%) | CPU terlalu lemah. Pilih instance dengan core lebih banyak, atau coba `--workers 6`. |
