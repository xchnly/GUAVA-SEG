"""Jalankan benchmark JambuIn di server GPU sendiri / sewaan (Vast.ai, RunPod, PC lab) tanpa Google Drive.

Protokol, split, dan metrik SAMA PERSIS dengan notebook Colab/Kaggle, jadi hasilnya bisa digabung di notebook 10.

Contoh dengan Google Drive (rclone, remote bernama "gdrive"):
    python code/run_vast.py --drive gdrive:JambuIn_Benchmark --smoke   # uji 1 epoch dulu
    python code/run_vast.py --drive gdrive:JambuIn_Benchmark           # 4 model default, semua seed/fold
  -> data diambil dari Drive (data/jambuin_data.zip), hasil yang sudah ada di Drive dilewati, dan setiap
     run yang selesai dikirim ke Drive (results/, weights/, logs/) tiap --sync-min menit + di akhir.

Tanpa Drive:
    python code/run_vast.py --data jambuin_data.zip

Urutan: seed 10 untuk SEMUA model dulu, baru seed 20, 30, ... Jadi kalau berhenti di tengah, hasil 5-fold
seed 10 semua model sudah lengkap. Run yang sudah punya JSON hasil dilewati (aman dijalankan ulang).
"""
import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jambuin_common as C  # noqa: E402

DEFAULT_MODELS = ["maskrcnn_r50", "segformer_b0", "segnext_t", "mask2former_swint"]


def prepare_data_file(data, root):
    """--data boleh jambuin_data.zip, kaggle_bundle.zip (berisi jambuin_data.zip), atau folder hasil ekstrak."""
    data = Path(data).expanduser().resolve()
    if not data.exists():
        sys.exit(f"File data tidak ditemukan: {data}")
    if data.is_dir():
        return data
    with zipfile.ZipFile(data) as z:
        names = z.namelist()
        inner = [n for n in names if n.endswith("jambuin_data.zip")]
        if not inner:
            if "splits.json" in names:
                return data  # sudah jambuin_data.zip
            sys.exit(f"{data.name} tidak berisi splits.json maupun jambuin_data.zip")
        dst = root / "data" / "jambuin_data.zip"
        if not dst.exists() or dst.stat().st_size != z.getinfo(inner[0]).file_size:
            print(f"Mengekstrak {inner[0]} dari {data.name} ...", flush=True)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(inner[0]) as fi, open(dst, "wb") as fo:
                while True:
                    b = fi.read(1 << 24)
                    if not b:
                        break
                    fo.write(b)
        return dst


def check_gpu():
    import torch
    if not torch.cuda.is_available():
        if os.environ.get("JAMBUIN_ALLOW_CPU"):  # hanya untuk uji kode
            print("PERINGATAN: tanpa GPU (JAMBUIN_ALLOW_CPU)", flush=True)
            return
        sys.exit("CUDA tidak terdeteksi. Pastikan instance punya GPU dan PyTorch versi CUDA terpasang.")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    print(f"GPU: {name} ({arch}), torch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)
    hint = ("Untuk RTX 50xx (Blackwell) perlu PyTorch CUDA 12.8+:\n"
            "  pip install -U torch torchvision --index-url https://download.pytorch.org/whl/cu128")
    if arch not in torch.cuda.get_arch_list():
        print(f"PERINGATAN: {arch} tidak ada di daftar arsitektur PyTorch ini. {hint}", flush=True)
    try:
        x = torch.randn(256, 256, device="cuda")
        (x @ x).sum().item()  # uji kernel benar-benar jalan
    except Exception as e:
        sys.exit(f"GPU gagal menjalankan kernel: {e}\n{hint}")


# --------------------------------------------------------------------------
# Google Drive lewat rclone
# --------------------------------------------------------------------------
def rclone(*args, quiet=False):
    cmd = ["rclone", *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and not quiet:
        print(f"[rclone] GAGAL: {' '.join(cmd)}\n{r.stderr.strip()[-1500:]}", flush=True)
    return r.returncode == 0


def check_rclone(drive):
    if shutil.which("rclone") is None:
        sys.exit("rclone belum terpasang. Jalankan:  curl https://rclone.org/install.sh | bash")
    remote = drive.split(":", 1)[0] + ":"
    if not rclone("lsd", remote, "--max-depth", "1", quiet=True):
        sys.exit(f"Remote rclone '{remote}' belum dikonfigurasi atau tidak bisa diakses. Lihat TUTORIAL_VAST.md "
                 "(rclone config).")
    if not rclone("lsf", f"{drive}/data", "--max-depth", "1", quiet=True):
        sys.exit(f"Folder {drive}/data tidak ditemukan di Drive. Periksa nama folder (huruf besar/kecil berpengaruh).")


def pull_from_drive(drive, root, need_data):
    if need_data:
        print(f"Mengunduh {drive}/data/jambuin_data.zip ...", flush=True)
        if not rclone("copy", f"{drive}/data/jambuin_data.zip", str(root / "data"), "--progress"):
            sys.exit("Gagal mengunduh jambuin_data.zip dari Drive (jalankan notebook 00 di Colab dulu).")
    # Hasil yang sudah ada di Drive (dari Colab/Kaggle/sesi Vast sebelumnya) -> dilewati, tidak dilatih ulang
    rclone("copy", f"{drive}/results", str(root / "results"), "--include", "*.json", quiet=True)  # boleh belum ada
    n = sum(1 for _ in (root / "results").rglob("*.json"))
    print(f"Hasil di Drive: {n} run sudah selesai (akan dilewati).", flush=True)


def push_to_drive(drive, root):
    ok = rclone("copy", str(root / "results"), f"{drive}/results", "--include", "*.json",
                "--include", "*.error.txt")
    ok &= rclone("copy", str(root / "weights"), f"{drive}/weights", "--include", "*.pt", "--include", "*.pth")
    ok &= rclone("copy", str(root / "logs"), f"{drive}/logs")
    if (root / "results_smoke").exists():
        rclone("copy", str(root / "results_smoke"), f"{drive}/results_smoke", "--include", "*.json")
    return ok


class DriveSync(threading.Thread):
    """Kirim hasil ke Drive tiap `minutes` menit di latar belakang."""

    def __init__(self, drive, root, minutes):
        super().__init__(daemon=True)
        self.drive, self.root, self.sec = drive, root, max(1.0, minutes) * 60
        self.stop = threading.Event()

    def run(self):
        while not self.stop.wait(self.sec):
            if push_to_drive(self.drive, self.root):
                print(f"[{C.now()}] hasil tersinkron ke {self.drive}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive", default=None,
                    help="folder Drive lewat rclone, mis. gdrive:JambuIn_Benchmark (ambil data, kirim hasil)")
    ap.add_argument("--sync-min", type=float, default=10, help="interval kirim hasil ke Drive (menit), default 10")
    ap.add_argument("--data", default=None,
                    help="kaggle_bundle.zip / jambuin_data.zip / folder data (tidak perlu bila memakai --drive)")
    ap.add_argument("--root", default="/workspace/JambuIn_Benchmark", help="folder hasil (results/, weights/)")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help=f"default: {' '.join(DEFAULT_MODELS)}")
    ap.add_argument("--datasets", nargs="+", default=list(C.DATASETS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.SEEDS))
    ap.add_argument("--folds", nargs="+", type=int, default=list(C.FOLDS))
    ap.add_argument("--save-weights", default="seed10_fold0", help="'seed10_fold0' (default), 'all', atau 'none'")
    ap.add_argument("--hours", type=float, default=None, help="batas jam (opsional): tidak memulai run baru setelahnya")
    ap.add_argument("--import-results", nargs="*", default=[], help="zip/folder hasil sebelumnya untuk digabung")
    ap.add_argument("--workers", type=int, default=None, help="worker DataLoader (default: jumlah CPU - 1, maks 8)")
    ap.add_argument("--smoke", action="store_true", help="uji 1 epoch: gabungan, seed 10, fold 0")
    a = ap.parse_args()

    unknown = [m for m in a.models if m not in C.FAMILY]
    if unknown:
        sys.exit(f"Model tidak dikenal: {unknown}. Pilihan: {list(C.FAMILY)}")
    if a.workers:
        os.environ["JAMBUIN_WORKERS"] = str(a.workers)

    if not a.drive and not a.data:
        sys.exit("Isi --drive (mis. gdrive:JambuIn_Benchmark) atau --data (path jambuin_data.zip).")
    drive = a.drive.rstrip("/") if a.drive else None
    root = Path(a.root)
    for d in ["data", "results", "weights", "logs"]:
        (root / d).mkdir(parents=True, exist_ok=True)
    check_gpu()
    if drive:
        check_rclone(drive)
        pull_from_drive(drive, root, need_data=a.data is None)
    data_src = prepare_data_file(a.data or root / "data" / "jambuin_data.zip", root)
    work = root.parent
    C.setup(root, local=work / "jambuin_data", runs=work / "jambuin_runs", data_src=data_src)
    for src in a.import_results:
        C.import_results(src)
    C.sync_local_data()
    syncer = None
    if drive:
        syncer = DriveSync(drive, root, a.sync_min)
        syncer.start()

    datasets, seeds, folds = (["gabungan"], [10], [0]) if a.smoke else (a.datasets, a.seeds, a.folds)
    deadline = time.time() + a.hours * 3600 if a.hours else None
    n_plan = len(a.models) * len(datasets) * len(seeds) * len(folds)
    print(f"\n{C.now()}  {n_plan} run direncanakan: models={a.models} datasets={datasets} seeds={seeds} "
          f"folds={folds}{' [SMOKE]' if a.smoke else ''}\n", flush=True)

    t0 = time.time()
    try:
        for seed in seeds:                       # seed 10 untuk semua model dulu
            for mk in a.models:
                if deadline and time.time() > deadline:
                    break
                C.run_experiments(mk, C.get_train_fn(mk), datasets, [seed], folds, smoke=a.smoke,
                                  save_weights=a.save_weights, deadline=deadline)
    finally:                                     # juga saat Ctrl+C / error: kirim yang sudah selesai
        if syncer:
            syncer.stop.set()
            print("Mengirim hasil terakhir ke Drive ...", flush=True)
            print("OK" if push_to_drive(drive, root) else "Sebagian gagal, jalankan ulang perintah yang sama nanti.",
                  flush=True)
    print(f"\n{C.now()}  selesai dalam {(time.time() - t0) / 3600:.1f} jam", flush=True)

    try:
        print(C.progress(a.models).to_string())
        print(C.quick_summary(a.models).to_string())
    except Exception as e:  # ringkasan tidak boleh menggagalkan ekspor
        print("ringkasan gagal:", e)
    C.export_results(work / f"hasil_vast_{dt.datetime.now():%Y%m%d_%H%M}.zip")


if __name__ == "__main__":
    main()
