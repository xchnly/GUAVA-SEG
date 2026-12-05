"""Membuat semua notebook Colab dari satu template. Jalankan: python tools/make_notebooks.py"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1]

MOUNT = """# 1) Hubungkan Google Drive. Semua notebook, kode, data, dan hasil ada di folder yang sama.
from google.colab import drive
drive.mount('/content/drive')

ROOT = '/content/drive/MyDrive/JambuIn_Benchmark'   # ubah bila nama folder berbeda
import os, sys
assert os.path.exists(f'{ROOT}/code/jambuin_common.py'), f'Folder kode tidak ditemukan di {ROOT}/code'
sys.path.insert(0, f'{ROOT}/code')
!nvidia-smi --query-gpu=name,memory.total --format=csv"""

SETUP = """# 3) Muat kode bersama dan salin dataset ke disk lokal Colab
import importlib, jambuin_common as C
importlib.reload(C)
C.setup(ROOT)
C.sync_local_data()
print(C.PROTOCOL)"""

CONFIG = """# 4) Konfigurasi run. Protokol (imgsz 640, 100 epoch, batch 8, split) sama untuk semua notebook.
MODELS   = {models}
DATASETS = ['primer', 'sekunder', 'gabungan']
SEEDS    = [10, 20, 30, 40, 50]
FOLDS    = [0, 1, 2, 3, 4]
SAVE_WEIGHTS = 'seed10_fold0'   # 'seed10_fold0' | 'seed10' | 'all' | 'none'
SMOKE_TEST   = False            # True = uji cepat 1 epoch (hasil ke results_smoke/, tidak dipakai analisis)

total = len(MODELS) * len(DATASETS) * len(SEEDS) * len(FOLDS)
print(f'{{total}} run untuk notebook ini (est. {est} menit/run di GPU T4)')"""

RUN = """# 5) Jalankan. Aman dijalankan ulang: run yang sudah punya JSON hasil dilewati.
#    Bila Colab terputus, cukup jalankan ulang sel 1-5.
import {module} as M
importlib.reload(M)
for mk in MODELS:
    if SMOKE_TEST:
        C.run_experiments(mk, M.make_train_fn(mk), ['gabungan'], [10], [0], smoke=True, stop_on_error=True)
    else:
        C.run_experiments(mk, M.make_train_fn(mk), DATASETS, SEEDS, FOLDS, save_weights=SAVE_WEIGHTS)"""

PROGRESS = """# 6) Progres dan ringkasan sementara (uji pada dataset yang sama dengan data latih)
display(C.progress(MODELS))
display(C.quick_summary(MODELS))"""

NB = [
    ("01_yolov8_seg.ipynb", "YOLOv8-Seg (n dan s)", "YOLO", ["yolov8n", "yolov8s"], "models_yolo",
     "!pip -q install -U ultralytics pycocotools", "10-20",
     "Baseline yang paling banyak dipakai di penelitian jambu. Bobot awal COCO (`yolov8n-seg.pt`, `yolov8s-seg.pt`). "
     "Resep latih bawaan Ultralytics; augmentasi bisa disamakan dengan model lain via `C.PROTOCOL['yolo_aug']='matched'`."),
    ("02_yolo11_seg.ipynb", "YOLO11-Seg (n dan s)", "YOLO", ["yolo11n", "yolo11s"], "models_yolo",
     "!pip -q install -U ultralytics pycocotools", "10-20", "Generasi penengah antara YOLOv8 dan YOLO26."),
    ("03_yolo26_seg.ipynb", "YOLO26-Seg (n dan s)", "YOLO", ["yolo26n", "yolo26s"], "models_yolo",
     "!pip -q install -U ultralytics pycocotools", "10-20",
     "Kandidat utama model akhir (end-to-end tanpa NMS)."),
    ("04_mask_rcnn.ipynb", "Mask R-CNN ResNet50-FPN", "CNN", ["maskrcnn_r50"], "models_instance",
     "!pip -q install pycocotools", "25-35",
     "Pembanding dua tahap (instance). torchvision, bobot awal COCO, `min_size=max_size=640`."),
    ("05_deeplabv3plus.ipynb", "DeepLabV3+ MobileNetV2", "CNN", ["deeplabv3p_mnv2"], "models_semantic",
     "!pip -q install segmentation-models-pytorch pycocotools", "8-12",
     "CNN ringan semantic (segmentation_models_pytorch), encoder ImageNet."),
    ("06_unet.ipynb", "U-Net ResNet34", "CNN", ["unet_r34"], "models_semantic",
     "!pip -q install segmentation-models-pytorch pycocotools", "10-15",
     "CNN klasik encoder-decoder dengan skip connection, encoder ResNet34 ImageNet (24,4 juta parameter)."),
    ("07_segformer.ipynb", "SegFormer MiT-B0", "Transformer", ["segformer_b0"], "models_semantic",
     "!pip -q install -U transformers pycocotools", "8-12",
     "Transformer ringan semantic, `nvidia/mit-b0` (HuggingFace)."),
    ("08_segnext.ipynb", "SegNeXt MSCAN-T", "Transformer", ["segnext_t"], "models_semantic",
     "!pip -q install pycocotools", "8-12",
     "Attention konvolusional (MSCAN-T + LightHamHead), implementasi PyTorch murni (`code/segnext.py`, tanpa mmcv). "
     "Bobot ImageNet MSCAN-T diunduh dari OpenMMLab; bila gagal, unggah `mscan_t_20230227-119e8c9f.pth` ke "
     "`JambuIn_Benchmark/pretrained/mscan_t.pth`."),
    ("09_mask2former.ipynb", "Mask2Former Swin-T", "Transformer", ["mask2former_swint"], "models_instance",
     "!pip -q install -U transformers pycocotools", "35-50",
     "Batas atas akurasi Transformer (instance). `facebook/mask2former-swin-tiny-coco-instance`. "
     "Pada GPU < 24 GB dipakai batch fisik 4 x akumulasi 2 (batch efektif tetap 8). Paling berat; "
     "disarankan GPU L4/A100."),
]


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


def model_nb(fname, title, family, models, module, pip, est, desc):
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(f"# {fname[:2]} · {title}\n\n**Family:** {family} · **Model key:** {', '.join(f'`{m}`' for m in models)}\n\n{desc}\n\n"
           "Protokol bersama (sama untuk semua notebook): gambar sisi terpanjang 640 (pad ke 640x640), 100 epoch, "
           "batch efektif 8, split ulang 5 seed (10, 20, 30, 40, 50) x 5 fold *stratified group k-fold* "
           "(train ~70% / val ~10% / test ~20%), dataset `primer`, `sekunder`, `gabungan`. Setiap model diuji di fold uji "
           "ketiga dataset (lintas dataset). Metrik bersama: mIoU, Dice, precision, recall tingkat piksel; model instance "
           "juga mask mAP (pycocotools). Hasil per run: `results/<model>/<dataset>/s<seed>_f<fold>.json`.\n\n"
           "**Sebelumnya:** jalankan `00_persiapan_data.ipynb` sekali. Runtime: *Runtime → Change runtime type → GPU*."),
        code(MOUNT),
        code(f"# 2) Pustaka\n{pip}"),
        code(SETUP),
        code(CONFIG.format(models=repr(models), est=est)),
        code(RUN.format(module=module)),
        code(PROGRESS),
        md("Tip: beberapa sesi Colab (akun/tab berbeda) boleh menjalankan notebook ini bersamaan. Run yang sedang "
           "dikerjakan sesi lain dikunci dengan file `.lock`, jadi tidak dikerjakan dua kali. Untuk membagi kerja, "
           "ubah `SEEDS` atau `DATASETS` di sel 4 (mis. sesi A `SEEDS=[10,20]`, sesi B `SEEDS=[30,40,50]`)."),
    ]
    nb.metadata = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    nbf.write(nb, OUT / fname)


def prep_nb():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# 00 · Persiapan data dan split ulang\n\nJalankan **sekali** sebelum notebook model mana pun.\n\n"
           "> **PENTING:** URL gambar di file ndjson memakai tanda tangan yang **kedaluwarsa 4 Desember 2026 "
           "(11:30 UTC)**. Jalankan notebook ini sebelum tanggal itu. Setelah selesai, gambar asli tersimpan di "
           "`data/original_images.zip` di Drive, jadi URL tidak dibutuhkan lagi.\n\n"
           "Yang dilakukan:\n"
           "1. Membaca `data/dataset_guava-primer.ndjson` dan `data/dataset_guava-sekunder.ndjson`.\n"
           "2. Menyatukan kelas: primer `{0: Sehat, 1: Tidak Sehat}` dan sekunder `{0: DISEASE, 1: HEALTHY}` menjadi "
           "`0 = sehat`, `1 = tidak_sehat` (semantic: `0 latar`, `1 sehat`, `2 tidak_sehat`).\n"
           "3. Mengunduh gambar, resize sisi terpanjang 640 (sekali untuk semua model), menulis label YOLO dan mask PNG.\n"
           "4. Membuat **grup anti-kebocoran**: foto primer burst (jeda <= 10 detik) dan gambar hampir kembar "
           "(pHash) selalu masuk ke fold yang sama.\n"
           "5. **Split ulang** (pembagian train/val asli di ndjson diabaikan): untuk tiap seed 10, 20, 30, 40, 50 dibuat 5 fold "
           "*StratifiedGroupKFold* (strata = sumber x label gambar). Dalam tiap fold, 1/8 data latih menjadi val. "
           "Fold `gabungan` = fold `primer` ∪ fold `sekunder`, sehingga satu gambar selalu punya peran yang sama "
           "di ketiga dataset dan perbandingan antardataset berpasangan.\n"
           "6. Menyimpan `data/meta.json`, `data/splits.json`, `data/jambuin_data.zip`, `data/cek_duplikat.jpg`."),
        code(MOUNT.replace("assert os.path.exists(f'{ROOT}/code/jambuin_common.py'), f'Folder kode tidak ditemukan di {ROOT}/code'\n",
                           "os.makedirs(ROOT, exist_ok=True)\n")),
        code("# (Opsional) Ambil kode dari GitHub bila folder code/ belum ada di Drive.\n"
             "# Repo privat: ganti URL dengan https://<TOKEN>@github.com/xchnly/GUAVA-SEG.git atau unggah folder secara manual.\n"
             "REPO = 'https://github.com/xchnly/GUAVA-SEG.git'\n"
             "if not os.path.exists(f'{ROOT}/code/jambuin_common.py'):\n"
             "    !git clone -q --depth 1 $REPO /content/GUAVA-SEG\n"
             "    !cp -rn /content/GUAVA-SEG/. \"$ROOT\"/\n"
             "!ls \"$ROOT\" \"$ROOT/data\""),
        code("!pip -q install pycocotools scikit-learn\n"
             "sys.path.insert(0, f'{ROOT}/code')\n"
             "import importlib, jambuin_common as C\nimportlib.reload(C)\nC.setup(ROOT)"),
        code("# Unduh + bangun dataset + split ulang (sekitar 5-15 menit)\n"
             "meta, splits = C.prepare_data(f'{ROOT}/data', workers=16, keep_original=True)"),
        code("# Periksa pasangan gambar yang dianggap hampir kembar (digabung ke grup yang sama)\n"
             "from IPython.display import Image, display\n"
             "p = f'{ROOT}/data/cek_duplikat.jpg'\n"
             "display(Image(p)) if os.path.exists(p) else print('Tidak ada pasangan hampir kembar.')"),
        code("# Ringkasan split: jumlah gambar per seed/fold/bagian/dataset dan sebaran label\n"
             "C.sync_local_data(force=True)\n"
             "df = C.split_summary()\n"
             "df.to_csv(f'{ROOT}/data/ringkasan_split.csv', index=False)\n"
             "display(df[(df.seed == 10)].pivot_table(index=['fold', 'part'], columns='dataset', values='n'))\n"
             "display(df.groupby(['part', 'dataset'])[['n', 'sehat', 'tidak_sehat', 'kosong']].mean().round(1))"),
        code("# Cek visual: gambar + mask semantic (hijau = sehat, merah = tidak sehat)\n"
             "import cv2, numpy as np, matplotlib.pyplot as plt\n"
             "ids = C.get_ids('primer', 10, 0, 'test')[:3] + C.get_ids('sekunder', 10, 0, 'test')[:3]\n"
             "fig, ax = plt.subplots(2, 3, figsize=(15, 10))\n"
             "for a, i in zip(ax.flat, ids):\n"
             "    img = C.load_image(i)[:, :, ::-1].copy(); m = C.load_sem(i)\n"
             "    over = img.copy(); over[m == 1] = (0, 200, 0); over[m == 2] = (230, 0, 0)\n"
             "    a.imshow((0.55 * img + 0.45 * over).astype(np.uint8)); a.set_title(i); a.axis('off')\n"
             "plt.tight_layout()"),
        code("# (Opsional, untuk Kaggle) Buat paket unggahan Kaggle: folder code/ + jambuin_data.zip\n"
             "import zipfile, pathlib\n"
             "dst = pathlib.Path(ROOT) / 'kaggle_bundle.zip'\n"
             "with zipfile.ZipFile(dst, 'w', zipfile.ZIP_STORED) as z:\n"
             "    for f in sorted(pathlib.Path(ROOT, 'code').glob('*.py')):\n"
             "        z.write(f, f'code/{f.name}')\n"
             "    z.write(pathlib.Path(ROOT, 'data', 'jambuin_data.zip'), 'jambuin_data.zip')\n"
             "print(dst, round(dst.stat().st_size / 1e6, 1), 'MB  -> unduh lalu unggah sebagai Kaggle Dataset (lihat TUTORIAL_KAGGLE.md)')"),
        md("Selesai. Lanjutkan ke notebook `01` sampai `09` dalam urutan apa pun (boleh paralel di beberapa sesi), "
           "lalu `10_analisis_hasil.ipynb`.\n\n"
           "**Jangan menjalankan ulang `prepare_data` setelah training dimulai**: split yang sama harus dipakai semua "
           "model. Bila terpaksa (mis. data berubah), hapus folder `results/` agar semua model dilatih ulang pada split baru."),
    ]
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    nbf.write(nb, OUT / "00_persiapan_data.ipynb")


def analysis_nb():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# 10 · Analisis hasil benchmark\n\nMembaca semua `results/*/*/*.json` lalu membuat tabel rata-rata ± simpangan "
           "baku, efisiensi, lintas dataset, uji statistik, grafik, dan file Excel `analysis/hasil_benchmark.xlsx`.\n\n"
           "Bisa dijalankan kapan saja (juga saat sebagian run belum selesai); tabel memakai run yang sudah ada. "
           "Tidak butuh GPU."),
        code(MOUNT.replace("!nvidia-smi --query-gpu=name,memory.total --format=csv", "")),
        code("import importlib, pandas as pd, jambuin_common as C, analysis as A\n"
             "importlib.reload(C); importlib.reload(A)\nC.setup(ROOT)\n"
             "# Gabungkan hasil dari Kaggle/akun lain: taruh file hasil_kaggle_*.zip di folder hasil_kaggle/ di Drive\n"
             "C.import_results(f'{ROOT}/hasil_kaggle')\n"
             "pd.set_option('display.max_columns', 50); pd.set_option('display.width', 250)\n"
             "df = C.load_results()\nprint(df.shape)\ndisplay(C.progress())"),
        md("## 1. Akurasi (latih dan uji pada dataset yang sama)\nRata-rata ± sd dari semua seed x fold. "
           "mIoU = rata-rata IoU 3 kelas (latar, sehat, tidak sehat); mIoU_fg = rata-rata 2 kelas buah. "
           "mAP hanya untuk model instance."),
        code("display(A.mean_std_table(df))"),
        md("## 2. Efisiensi\nParameter, GFLOPs (input 1x3x640x640), latency forward GPU batch 1 (median 100 iterasi "
           "setelah warmup), dan latency end-to-end (praproses + model + pascaproses) per gambar uji. "
           "Bandingkan latency hanya untuk GPU yang sama."),
        code("display(A.efficiency_table(df))"),
        md("## 3. Lintas dataset (mIoU)\nBaris = dataset latih, kolom = fold uji dataset. Diagonal = in-domain."),
        code("display(A.cross_dataset(df, 'mIoU').round(4))"),
        md("## 4. Efek kombinasi dataset\nPada fold uji yang sama: latih dataset sendiri vs latih gabungan vs latih "
           "dataset lain (lintas domain)."),
        code("display(A.dataset_effect(df, 'mIoU').round(4))"),
        md("## 5. Uji statistik\nFriedman lintas model (blok = 25 pasangan seed x fold). Uji berpasangan terhadap model "
           "terbaik: Wilcoxon signed-rank dan *corrected resampled t-test* Nadeau & Bengio (2003), yang memperhitungkan "
           "tumpang tindih data latih antarfold, keduanya dikoreksi Holm. Dengan 25 pasangan, p < 0,05 bisa dicapai "
           "(berbeda dengan 5 fold saja yang minimal p = 0,0625)."),
        code("for ds in C.DATASETS:\n    info, t = A.stat_tests(df, ds, 'mIoU')\n    if info:\n"
             "        print(info)\n        display(t.round(4))"),
        md("## 6. Aturan pemilihan model (ditulis sebelum melihat hasil)\nKandidat = model dengan rata-rata mIoU "
           "tidak lebih dari 0,01 di bawah model terbaik; dipilih yang latency-nya paling rendah."),
        code("for ds in C.DATASETS:\n    tab, pick = A.selection_rule(df, ds, 'mIoU', tol=0.01)\n"
             "    print(f'== {ds}: terpilih -> {pick}')\n    display(tab.round(4))"),
        md("## 7. Grafik"),
        code("fig = A.plot_box(df, 'mIoU'); fig.savefig(f'{ROOT}/analysis/box_mIoU.png', dpi=200)\n"
             "for ds in C.DATASETS:\n    if (df.train_ds == ds).any():\n"
             "        f = A.plot_pareto(df, ds); f.savefig(f'{ROOT}/analysis/pareto_{ds}.png', dpi=200)"),
        md("## 8. Ekspor"),
        code("A.export_excel(df, f'{ROOT}/analysis/hasil_benchmark.xlsx')\n"
             "df.to_csv(f'{ROOT}/analysis/semua_run.csv', index=False)\nprint('Tersimpan di', f'{ROOT}/analysis')"),
    ]
    nb.metadata = {"colab": {"provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}
    nbf.write(nb, OUT / "10_analisis_hasil.ipynb")


K_FIND = """# 1) Temukan kode dan data dari Kaggle Dataset (Add Input). GPU: Settings -> Accelerator -> GPU T4 x2.
import glob, os, sys, time
T0 = time.time()
cands = sorted(glob.glob('/kaggle/input/**/code/jambuin_common.py', recursive=True))
assert cands, 'Folder code/ tidak ditemukan. Tambahkan Kaggle Dataset hasil kaggle_bundle.zip lewat "Add Input".'
CODE = os.path.dirname(cands[0])
sys.path.insert(0, CODE)
print('CODE =', CODE)
!nvidia-smi --query-gpu=index,name,memory.total --format=csv"""

K_PIP = """# 2) Pustaka (Settings -> Internet harus ON)
!pip -q install -U ultralytics segmentation-models-pytorch pycocotools"""

K_SETUP = """# 3) Siapkan folder hasil, gabungkan hasil sebelumnya (bila ada di Input), ekstrak dataset
import importlib, jambuin_common as C
C.setup()                          # hasil -> /kaggle/working/JambuIn_Benchmark (tersimpan sebagai Output)
C.import_results('/kaggle/input')  # output versi sebelumnya / hasil Colab yang ditambahkan sebagai Input
C.sync_local_data()
display(C.progress())"""

K_CONFIG = """# 4) Konfigurasi. Protokol (640, 100 epoch, batch 8, split) sama persis dengan notebook Colab.
MODELS   = {models}
DATASETS = ['primer', 'sekunder', 'gabungan']
SEEDS    = [10, 20, 30, 40, 50]
FOLDS    = [0, 1, 2, 3, 4]
SAVE_WEIGHTS  = 'seed10_fold0'
SMOKE_TEST    = False   # True = uji 1 epoch
TIME_BUDGET_H = 11.0    # Kaggle memutus sesi pada 12 jam; tidak memulai run baru setelah batas ini"""

K_RUN = """# 5) Jalankan 1 proses per GPU (T4 x2 = 2 run paralel). Log lengkap: JambuIn_Benchmark/logs/worker_gpu*.log
import json, subprocess, torch
n_gpu = max(1, torch.cuda.device_count())
cfg = dict(root=str(C.ROOT), local=str(C.LOCAL), runs=str(C.RUNS), data_src=str(C.DATA_SRC), models=MODELS,
           datasets=['gabungan'] if SMOKE_TEST else DATASETS, seeds=[10] if SMOKE_TEST else SEEDS,
           folds=[0] if SMOKE_TEST else FOLDS, smoke=SMOKE_TEST, save_weights=SAVE_WEIGHTS,
           deadline=T0 + TIME_BUDGET_H * 3600, yolo_aug=C.PROTOCOL['yolo_aug'])
cfg_path = '/kaggle/working/jambuin_job.json'
json.dump(cfg, open(cfg_path, 'w'))
procs, logs = [], []
for g in range(n_gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED='1',
               JAMBUIN_WORKERS=str(max(1, (os.cpu_count() or 2) // n_gpu)))
    lp = f'{C.ROOT}/logs/worker_gpu{g}.log'
    logs.append(lp)
    procs.append(subprocess.Popen([sys.executable, f'{CODE}/worker.py', '--config', cfg_path], env=env,
                                  stdout=open(lp, 'a'), stderr=subprocess.STDOUT))
    print(f'GPU {g}: worker dimulai (log {lp})')
    time.sleep(45)  # jeda agar kedua worker tidak berebut run pertama

KEYS = (' OK ', '== ', 'Traceback', 'Error', 'berhenti', 'worker GPU', 'epoch ', 'lewati')
pos = [0] * len(logs)
while True:
    alive = any(p.poll() is None for p in procs)
    for g, lp in enumerate(logs):
        with open(lp, errors='ignore') as f:
            f.seek(pos[g]); new = f.read(); pos[g] = f.tell()
        for line in new.splitlines():
            if any(k in line for k in KEYS):
                print(f'[gpu{g}] {line.strip()[:220]}')
    if not alive:
        break
    time.sleep(90)
print('kode keluar:', [p.returncode for p in procs])"""

K_END = """# 6) Ringkasan + ekspor hasil (unduh zip ini dari tab Output, lalu taruh di Drive/JambuIn_Benchmark/hasil_kaggle/)
display(C.progress(MODELS))
display(C.quick_summary(MODELS))
C.export_results()
import shutil; shutil.rmtree(str(C.LOCAL), ignore_errors=True)"""


def kaggle_nb(fname, title, family, models, est):
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(f"# Kaggle · {title}\n\n**Model key:** {', '.join(f'`{m}`' for m in models)} · estimasi {est} menit/run di T4\n\n"
           "Versi Kaggle dari notebook Colab dengan protokol, split, dan kode yang **identik**. Perbedaannya:\n"
           "- Data dan kode diambil dari Kaggle Dataset (`kaggle_bundle.zip` dari notebook 00), bukan Google Drive.\n"
           "- Dua GPU T4 dipakai sekaligus: satu proses training per GPU, sehingga 2 run berjalan paralel.\n"
           "- Jalankan lewat **Save Version → Save & Run All (Commit)** agar tetap berjalan walau browser ditutup "
           "(maks 12 jam). Run baru tidak dimulai setelah `TIME_BUDGET_H`.\n"
           "- Hasil ada di tab **Output** (`hasil_kaggle_*.zip`). Untuk melanjutkan, tambahkan Output versi sebelumnya "
           "sebagai Input; run yang sudah selesai otomatis dilewati.\n\n"
           "Pengaturan wajib: **Accelerator = GPU T4 x2**, **Internet = On** (perlu verifikasi nomor HP). "
           "Panduan lengkap: `TUTORIAL_KAGGLE.md`."),
        code(K_FIND), code(K_PIP), code(K_SETUP), code(K_CONFIG.format(models=repr(models))), code(K_RUN), code(K_END),
    ]
    nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}}
    (OUT / "kaggle").mkdir(exist_ok=True)
    nbf.write(nb, OUT / "kaggle" / fname)


if __name__ == "__main__":
    prep_nb()
    for args in NB:
        model_nb(*args)
    analysis_nb()
    for fname, title, family, models, module, pip, est, desc in NB:
        kaggle_nb("K" + fname, title, family, models, est)
    print("notebook dibuat di", OUT)
