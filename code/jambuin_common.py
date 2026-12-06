"""
JambuIn Benchmark: kode bersama untuk semua notebook.

Isi modul ini:
  * setup()            : menentukan folder Google Drive dan folder lokal Colab
  * prepare_data()     : unduh gambar dari ndjson, resize sisi terpanjang 640,
                         satukan kelas, buat label YOLO + mask semantic, deteksi
                         gambar kembar/burst, lalu split ulang 5 seed x 5 fold
  * sync_local_data()  : salin dataset siap pakai dari Drive ke /content (cepat)
  * evaluasi seragam   : mIoU / Dice / precision / recall tingkat piksel untuk
                         SEMUA model, dan mask mAP (pycocotools) untuk model instance
  * run_experiments()  : loop seed x dataset x fold, bisa dilanjutkan (resume),
                         hasil tiap run disimpan sebagai JSON di Drive

Protokol fairness (lihat PROTOCOL) dipakai bersama oleh semua notebook.
"""
from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import io
import json
import math
import os
import random
import re
import shutil
import socket
import sys
import time
import traceback
import zipfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

# OpenCV memakai thread sendiri; dikombinasikan dengan worker DataLoader (fork) bisa membuat proses macet (deadlock).
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)
import numpy as np

# --------------------------------------------------------------------------
# Konstanta protokol
# --------------------------------------------------------------------------
CLASS_NAMES = ["sehat", "tidak_sehat"]          # id kelas instance: 0, 1
SEM_NAMES = ["latar", "sehat", "tidak_sehat"]   # id kelas semantic: 0, 1, 2
IGNORE = 255
DATASETS = ["primer", "sekunder", "gabungan"]
SEEDS = [10, 20, 30, 40, 50]
N_FOLDS = 5
FOLDS = list(range(N_FOLDS))
SPLIT_VERSION = "v1"

PROTOCOL = dict(
    imgsz=640,            # semua model: input 640 (sisi terpanjang 640, pad ke 640x640)
    epochs=100,           # sama untuk semua model
    batch=8,              # batch efektif sama (akumulasi gradien bila GPU kecil)
    ckpt="last",          # 'last' = bobot epoch terakhir (semua model) | 'best_val'
    sem_conf=0.25,        # ambang skor instance -> peta kelas piksel
    map_conf=0.001,       # ambang skor untuk menghitung mAP
    max_det=100,
    mask_thr=0.5,
    val_every=10,         # evaluasi val (monitoring) tiap N epoch
    inner_val_splits=8,   # 1/8 dari data latih dipakai sebagai val -> ~70/10/20
    burst_gap_s=10,       # foto primer dengan jeda <= 10 detik = satu grup (burst)
    phash_thr=6,          # jarak Hamming pHash <= 6 = gambar hampir kembar
    yolo_aug="default",   # 'default' = resep Ultralytics | 'matched' = tanpa mosaic
    aug_scale=(0.5, 1.5), # augmentasi model non-YOLO
    lat_warmup=20,
    lat_iters=100,
    workers=None,         # None = otomatis dari jumlah CPU
)

FAMILY = {
    "yolov8n": "YOLO", "yolov8s": "YOLO", "yolo11n": "YOLO", "yolo11s": "YOLO",
    "yolo26n": "YOLO", "yolo26s": "YOLO",
    "maskrcnn_r50": "CNN", "deeplabv3p_mnv2": "CNN", "unet_r34": "CNN",
    "segformer_b0": "Transformer", "segnext_t": "Transformer", "mask2former_swint": "Transformer",
}
SEG_TYPE = {k: ("instance" if (k.startswith("yolo") or k in ("maskrcnn_r50", "mask2former_swint")) else "semantic")
            for k in FAMILY}

SOURCES = {
    "primer": dict(prefix="pri", ndjson="dataset_guava-primer.ndjson"),
    "sekunder": dict(prefix="sek", ndjson="dataset_guava-sekunder.ndjson"),
}
# nama kelas asli -> id kelas terpadu
NAME_TO_ID = {"sehat": 0, "healthy": 0, "tidak sehat": 1, "tidak_sehat": 1, "disease": 1, "diseased": 1, "sakit": 1}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PAD_RGB = (124, 116, 104)  # warna rata-rata ImageNet (RGB) untuk padding

# --------------------------------------------------------------------------
# Path
# --------------------------------------------------------------------------
ROOT: Path = None      # folder hasil (Colab: Google Drive; Kaggle: /kaggle/working/...)
LOCAL: Path = None     # dataset hasil ekstrak di disk lokal (cepat)
RUNS: Path = None      # folder kerja sementara per run
DATA_SRC: Path = None  # sumber dataset: jambuin_data.zip atau folder hasil ekstraknya


def platform():
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.path.isdir("/kaggle/input"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or "google.colab" in sys.modules:
        return "colab"
    return "local"


def find_kaggle_data(base="/kaggle/input"):
    """Cari jambuin_data.zip, atau folder berisi splits.json + images/ (Kaggle mengekstrak zip saat unggah)."""
    base = Path(base)
    if not base.exists():
        return None
    for p in sorted(base.rglob("jambuin_data.zip")):
        return p
    for p in sorted(base.rglob("splits.json")):
        if (p.parent / "images").is_dir() and (p.parent / "meta.json").exists():
            return p.parent
    return None


def _resolve_data_src():
    if _p_zip().exists():
        return _p_zip()
    if platform() == "kaggle":
        return find_kaggle_data()
    return None


def setup(root=None, local=None, runs=None, data_src=None):
    """Colab : setup('/content/drive/MyDrive/JambuIn_Benchmark')
    Kaggle: setup()  -> hasil di /kaggle/working/JambuIn_Benchmark, data dicari otomatis di /kaggle/input"""
    global ROOT, LOCAL, RUNS, DATA_SRC
    plat = platform()
    if root is None:
        if plat != "kaggle":
            raise ValueError("root wajib diisi di luar Kaggle")
        root = "/kaggle/working/JambuIn_Benchmark"
    ROOT = Path(root)
    tmp = {"colab": "/content", "kaggle": "/tmp"}.get(plat, str(ROOT / "_tmp"))
    LOCAL = Path(local or f"{tmp}/jambuin_data")
    RUNS = Path(runs or f"{tmp}/jambuin_runs")
    for d in ["data", "results", "weights", "analysis", "logs"]:
        (ROOT / d).mkdir(parents=True, exist_ok=True)
    DATA_SRC = Path(data_src) if data_src else _resolve_data_src()
    print(f"platform = {plat}\nROOT     = {ROOT}\nLOCAL    = {LOCAL}\nDATA_SRC = {DATA_SRC}")
    return ROOT


def _p_meta():
    return ROOT / "data" / "meta.json"


def _p_splits():
    return ROOT / "data" / "splits.json"


def _p_zip():
    return ROOT / "data" / "jambuin_data.zip"


# --------------------------------------------------------------------------
# Utilitas umum
# --------------------------------------------------------------------------
def seed_everything(seed: int, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
    except ImportError:
        pass


def n_workers():
    """Jumlah worker DataLoader: mengikuti jumlah CPU (Colab gratis 2, A100 Colab biasanya lebih banyak), maks 8."""
    if os.environ.get("JAMBUIN_WORKERS"):
        return int(os.environ["JAMBUIN_WORKERS"])
    if PROTOCOL.get("workers"):
        return int(PROTOCOL["workers"])
    return max(2, min(8, (os.cpu_count() or 2) - 1))


def loader_kwargs():
    """Argumen DataLoader bersama (model non-YOLO).
    Worker dibuat dengan 'forkserver' (bukan 'fork'): fork menyalin proses yang punya thread lain (HuggingFace,
    OpenCV, sinkronisasi Drive) sehingga worker bisa macet selamanya. timeout: bila tetap tidak ada batch selama
    10 menit, run berhenti dengan error (ditandai .error.txt) dan run berikutnya tetap jalan."""
    import functools
    import multiprocessing as mp
    nw = n_workers()
    state = dict(root=str(ROOT) if ROOT else None, local=str(LOCAL) if LOCAL else None, protocol=dict(PROTOCOL))
    kw = dict(num_workers=nw, worker_init_fn=functools.partial(worker_init, state=state))
    if nw > 0:
        kw.update(persistent_workers=True, timeout=600)
        if "forkserver" in mp.get_all_start_methods():
            kw["multiprocessing_context"] = mp.get_context("forkserver")
    return kw


def now():
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return dict(gpu=p.name, gpu_mem_gb=round(p.total_memory / 1024 ** 3, 1))
    except Exception:
        pass
    return dict(gpu="cpu", gpu_mem_gb=0)


def env_info():
    info = gpu_info()
    for mod in ["torch", "torchvision", "ultralytics", "transformers", "segmentation_models_pytorch", "timm"]:
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


# --------------------------------------------------------------------------
# 1. Persiapan data
# --------------------------------------------------------------------------
def _read_ndjson(path):
    lines = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    header = next(l for l in lines if l.get("type") == "dataset")
    images = [l for l in lines if l.get("type") == "image"]
    return header, images


def _class_map(header):
    m = {}
    for k, name in header["class_names"].items():
        key = name.strip().lower()
        if key not in NAME_TO_ID:
            raise ValueError(f"Nama kelas '{name}' tidak dikenal. Tambahkan ke NAME_TO_ID.")
        m[int(k)] = NAME_TO_ID[key]
    return m


def _fetch(url_or_path, dst, retries=4):
    if dst.exists() and dst.stat().st_size > 0:
        return True
    if not str(url_or_path).startswith("http"):
        shutil.copy(url_or_path, dst)
        return True
    import requests
    for a in range(retries):
        try:
            r = requests.get(url_or_path, timeout=60)
            r.raise_for_status()
            dst.write_bytes(r.content)
            return True
        except Exception as e:  # noqa
            err = e
            time.sleep(2 * (a + 1))
    print(f"  GAGAL unduh {dst.name}: {err}")
    return False


def _decode(path, w, h):
    """Decode dengan orientasi EXIF; bila ukuran tidak cocok dengan ndjson coba tanpa EXIF."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img.shape[1] == w and img.shape[0] == h:
        return img, "exif"
    img2 = cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img2.shape[1] == w and img2.shape[0] == h:
        return img2, "no_exif"
    # ukuran tetap tidak cocok: koordinat label ternormalisasi, jadi tetap dipakai
    return img, f"mismatch({img.shape[1]}x{img.shape[0]} vs {w}x{h})"


def _resize_long(img, size):
    h, w = img.shape[:2]
    s = size / max(h, w)
    if s == 1:
        return img
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (nw, nh), interpolation=interp)


def polys_to_pixels(polys, w, h):
    out = []
    for cls, coords in polys:
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2) * np.array([w, h], dtype=np.float32)
        out.append((cls, np.round(pts).astype(np.int32)))
    return out


def render_semantic(polys, w, h):
    """0 latar, 1 sehat, 2 tidak sehat. 'tidak sehat' digambar paling akhir (prioritas)."""
    m = np.zeros((h, w), np.uint8)
    pp = polys_to_pixels(polys, w, h)
    for target in (0, 1):
        for cls, pts in pp:
            if cls == target and len(pts) >= 3:
                cv2.fillPoly(m, [pts], int(cls + 1))
    return m


def render_instances(polys, w, h):
    cls_list, masks = [], []
    for cls, pts in polys_to_pixels(polys, w, h):
        if len(pts) < 3:
            continue
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [pts], 1)
        if m.sum() == 0:
            continue
        cls_list.append(cls)
        masks.append(m)
    return np.array(cls_list, dtype=np.int64), masks


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _phash_bits(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    med = np.median(d[1:])
    return (d > med).astype(np.uint8)


def prepare_data(ndjson_dir, workers=16, keep_original=True, local_build="/content/jambuin_build"):
    """Bangun dataset terpadu dan split ulang. Jalankan SEKALI di notebook 00."""
    from sklearn.model_selection import StratifiedGroupKFold
    warnings.filterwarnings("ignore", message="The least populated class")

    P = PROTOCOL
    build = Path(local_build)
    for sub in ["original", "images", "labels", "masks"]:
        (build / sub).mkdir(parents=True, exist_ok=True)

    records = []
    for ds, src in SOURCES.items():
        header, imgs = _read_ndjson(Path(ndjson_dir) / src["ndjson"])
        cmap = _class_map(header)
        print(f"[{ds}] '{header['name']}': {len(imgs)} gambar, kelas asli {header['class_names']} -> terpadu {cmap}")
        seen = set()
        for i, it in enumerate(sorted(imgs, key=lambda x: x["file"])):
            if it["file"] in seen:
                continue
            seen.add(it["file"])
            rid = f"{src['prefix']}_{len(seen):04d}"
            segs = it.get("annotations", {}).get("segments", []) or []
            polys = [(cmap[int(s[0])], [float(v) for v in s[1:]]) for s in segs if len(s) >= 7]
            records.append(dict(id=rid, ds=ds, orig_file=it["file"], url=it["url"], orig_w=it["width"],
                                orig_h=it["height"], orig_split=it.get("split"), polys=polys))

    # ---- unduh
    (build / "original").mkdir(exist_ok=True)
    print(f"Mengunduh {len(records)} gambar ...")

    def _dl(r):
        ext = Path(r["orig_file"]).suffix.lower() or ".jpg"
        dst = build / "original" / r["ds"] / (r["id"] + ext)
        dst.parent.mkdir(parents=True, exist_ok=True)
        r["_orig_path"] = str(dst)
        return _fetch(r["url"], dst)

    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(_dl, records))
    failed = [r["orig_file"] for r, o in zip(records, ok) if not o]
    if failed:
        raise RuntimeError(f"{len(failed)} gambar gagal diunduh (contoh: {failed[:5]}). Jalankan ulang sel ini.")

    # ---- resize, label, mask
    print("Resize ke sisi terpanjang 640, menulis label YOLO dan mask semantic ...")
    orient = {}
    hashes = []
    for r in records:
        img, how = _decode(r["_orig_path"], r["orig_w"], r["orig_h"])
        orient[how.split("(")[0]] = orient.get(how.split("(")[0], 0) + 1
        if how.startswith("mismatch"):
            print(f"  peringatan {r['orig_file']}: {how}")
        img = _resize_long(img, P["imgsz"])
        h, w = img.shape[:2]
        r["w"], r["h"] = w, h
        cv2.imwrite(str(build / "images" / f"{r['id']}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(build / "labels" / f"{r['id']}.txt", "w") as f:
            for cls, coords in r["polys"]:
                f.write(" ".join([str(cls)] + [f"{min(max(v, 0.0), 1.0):.6f}" for v in coords]) + "\n")
        cv2.imwrite(str(build / "masks" / f"{r['id']}.png"), render_semantic(r["polys"], w, h))
        n0 = sum(1 for c, _ in r["polys"] if c == 0)
        n1 = sum(1 for c, _ in r["polys"] if c == 1)
        r["n_sehat"], r["n_tidak_sehat"] = n0, n1
        r["label"] = "kosong" if n0 + n1 == 0 else ("tidak_sehat" if n1 > 0 else "sehat")
        hashes.append(_phash_bits(img))
    print("Orientasi:", orient)

    # ---- grup anti-kebocoran
    uf = _UF(len(records))
    n_burst = 0
    ts = []
    for i, r in enumerate(records):
        m = re.search(r"(\d{8})_(\d{6})", r["orig_file"])
        if r["ds"] == "primer" and m:
            ts.append((_dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"), i))
    ts.sort()
    for (t0, i0), (t1, i1) in zip(ts, ts[1:]):
        if (t1 - t0).total_seconds() <= P["burst_gap_s"]:
            uf.union(i0, i1)
            n_burst += 1
    H = np.stack(hashes)
    dist = (H[:, None, :] != H[None, :, :]).sum(-1)
    pairs = [(i, j) for i in range(len(records)) for j in range(i + 1, len(records)) if dist[i, j] <= P["phash_thr"]]
    cross = 0
    for i, j in pairs:
        uf.union(i, j)
        cross += records[i]["ds"] != records[j]["ds"]
    for i, r in enumerate(records):
        r["group"] = f"g{uf.find(i):04d}"
    gsizes = {}
    for r in records:
        gsizes[r["group"]] = gsizes.get(r["group"], 0) + 1
    print(f"Burst primer (jeda <= {P['burst_gap_s']} s): {n_burst} pasangan; pHash hampir kembar: {len(pairs)} pasangan "
          f"({cross} lintas dataset). Total grup: {len(gsizes)}, grup terbesar: {sorted(gsizes.values())[-5:]}")
    _save_dup_preview(build, records, pairs)

    # ---- split ulang: 5 seed x 5 fold, stratified + grouped, gabungan = primer U sekunder
    ids = np.array([r["id"] for r in records])
    y = np.array([f"{r['ds']}_{r['label']}" for r in records])
    groups = np.array([r["group"] for r in records])
    splits = {"version": SPLIT_VERSION, "protocol": {k: P[k] for k in ["inner_val_splits", "burst_gap_s", "phash_thr"]},
              "seeds": {}}
    for seed in SEEDS:
        outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        splits["seeds"][str(seed)] = {}
        for fold, (tr, te) in enumerate(outer.split(ids, y, groups)):
            inner = StratifiedGroupKFold(n_splits=P["inner_val_splits"], shuffle=True, random_state=seed + fold)
            itr, iva = next(inner.split(ids[tr], y[tr], groups[tr]))
            splits["seeds"][str(seed)][str(fold)] = dict(train=sorted(ids[tr][itr].tolist()),
                                                         val=sorted(ids[tr][iva].tolist()),
                                                         test=sorted(ids[te].tolist()))
    _check_splits(splits, records)

    meta = {"version": SPLIT_VERSION, "class_names": CLASS_NAMES, "sem_names": SEM_NAMES,
            "created": now(), "images": [{k: v for k, v in r.items() if not k.startswith("_") and k != "url"}
                                         for r in records]}
    json.dump(meta, open(_p_meta(), "w"))
    json.dump(splits, open(_p_splits(), "w"))
    json.dump(meta, open(build / "meta.json", "w"))
    json.dump(splits, open(build / "splits.json", "w"))

    print("Membuat zip dataset di Drive ...")
    _zip_dir(build, _p_zip(), include=["images", "labels", "masks", "meta.json", "splits.json"])
    if keep_original:
        _zip_dir(build, ROOT / "data" / "original_images.zip", include=["original"], compress=False)
    shutil.copy(build / "dup_preview.jpg", ROOT / "data" / "cek_duplikat.jpg") if (build / "dup_preview.jpg").exists() else None
    print("Selesai. File di Drive:", [p.name for p in (ROOT / "data").iterdir()])
    return meta, splits


def _save_dup_preview(build, records, pairs, n=12):
    if not pairs:
        return
    tiles = []
    for i, j in pairs[:n]:
        a = cv2.imread(str(build / "images" / f"{records[i]['id']}.jpg"))
        b = cv2.imread(str(build / "images" / f"{records[j]['id']}.jpg"))
        a, b = cv2.resize(a, (200, 200)), cv2.resize(b, (200, 200))
        t = np.concatenate([a, b], 1)
        cv2.putText(t, f"{records[i]['orig_file'][:22]}", (3, 15), 0, 0.4, (0, 255, 255), 1)
        cv2.putText(t, f"{records[j]['orig_file'][:22]}", (203, 15), 0, 0.4, (0, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[k:k + 3], 1) for k in range(0, len(tiles), 3)]
    cv2.imwrite(str(build / "dup_preview.jpg"), np.concatenate(rows, 0))


def _check_splits(splits, records):
    grp = {r["id"]: r["group"] for r in records}
    for s, folds in splits["seeds"].items():
        tests = []
        for f, d in folds.items():
            a, b, c = set(d["train"]), set(d["val"]), set(d["test"])
            assert not (a & b or a & c or b & c), "split bocor (id)"
            ga, gb, gc = {grp[i] for i in a}, {grp[i] for i in b}, {grp[i] for i in c}
            assert not (ga & gb or ga & gc or gb & gc), "split bocor (grup)"
            tests += d["test"]
        assert len(tests) == len(set(tests)) == len(records), "fold uji tidak menutup semua gambar"
    print("Cek split OK: tidak ada kebocoran id/grup, setiap gambar tepat sekali di fold uji per seed.")


def _zip_dir(src, dst, include, compress=True):
    src = Path(src)
    tmp = Path("/tmp") / Path(dst).name
    mode = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    with zipfile.ZipFile(tmp, "w", mode) as z:
        for inc in include:
            p = src / inc
            if p.is_file():
                z.write(p, inc)
            else:
                for f in sorted(p.rglob("*")):
                    if f.is_file():
                        z.write(f, f.relative_to(src))
    shutil.copy(tmp, dst)
    tmp.unlink()


def split_summary():
    meta, splits = load_meta(), load_splits()
    lab = {r["id"]: (r["ds"], r["label"]) for r in meta["images"]}
    rows = []
    for s, folds in splits["seeds"].items():
        for f, d in folds.items():
            for part in ["train", "val", "test"]:
                for ds in DATASETS:
                    sel = [i for i in d[part] if ds == "gabungan" or lab[i][0] == ds]
                    c = {k: 0 for k in ["sehat", "tidak_sehat", "kosong"]}
                    for i in sel:
                        c[lab[i][1]] += 1
                    rows.append(dict(seed=int(s), fold=int(f), part=part, dataset=ds, n=len(sel), **c))
    import pandas as pd
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Akses data
# --------------------------------------------------------------------------
_META = None
_SPLITS = None


def load_meta():
    global _META
    if _META is None:
        p = (LOCAL / "meta.json") if (LOCAL and (LOCAL / "meta.json").exists()) else _p_meta()
        _META = json.load(open(p))
        _META["by_id"] = {r["id"]: r for r in _META["images"]}
    return _META


def load_splits():
    global _SPLITS
    if _SPLITS is None:
        p = (LOCAL / "splits.json") if (LOCAL and (LOCAL / "splits.json").exists()) else _p_splits()
        _SPLITS = json.load(open(p))
    return _SPLITS


def sync_local_data(force=False):
    """Salin/ekstrak dataset (zip di Drive, atau Kaggle Dataset) ke disk lokal (jauh lebih cepat untuk training)."""
    global _META, _SPLITS, DATA_SRC
    if DATA_SRC is None or not Path(DATA_SRC).exists():
        DATA_SRC = _resolve_data_src()  # mis. zip baru dibuat prepare_data() setelah setup()
    src = DATA_SRC
    if src is None or not Path(src).exists():
        raise FileNotFoundError("Dataset (jambuin_data.zip) tidak ditemukan. Colab: jalankan notebook 00 dulu. "
                                "Kaggle: tambahkan Kaggle Dataset berisi jambuin_data.zip lewat 'Add Input'.")
    src = Path(src)
    sig = f"{src}|{src.stat().st_size if src.is_file() else (src / 'splits.json').stat().st_size}|" \
          f"{json.load(open(src / 'meta.json'))['created'] if src.is_dir() else int(src.stat().st_mtime)}"
    ok = LOCAL / ".ok"
    _META = _SPLITS = None
    if ok.exists() and ok.read_text() == sig and not force:
        print("Data lokal sudah ada:", LOCAL)
        return LOCAL
    if LOCAL.exists():
        shutil.rmtree(LOCAL)
    LOCAL.mkdir(parents=True)
    t = time.time()
    if src.is_file():
        with zipfile.ZipFile(src) as z:
            z.extractall(LOCAL)
    else:
        for name in ["images", "labels", "masks"]:
            shutil.copytree(src / name, LOCAL / name)
        for name in ["meta.json", "splits.json"]:
            shutil.copy(src / name, LOCAL / name)
    ok.write_text(sig)
    _META = _SPLITS = None
    print(f"Data diekstrak ke {LOCAL} dalam {time.time() - t:.0f} s: {len(list((LOCAL / 'images').glob('*.jpg')))} gambar")
    return LOCAL


def get_ids(ds, seed, fold, part):
    ids = load_splits()["seeds"][str(seed)][str(fold)][part]
    if ds == "gabungan":
        return list(ids)
    pre = SOURCES[ds]["prefix"] + "_"
    return [i for i in ids if i.startswith(pre)]


def ds_of(img_id):
    return "primer" if img_id.startswith("pri_") else "sekunder"


def img_path(img_id):
    return LOCAL / "images" / f"{img_id}.jpg"


def load_image(img_id):
    return cv2.imread(str(img_path(img_id)), cv2.IMREAD_COLOR)


def load_sem(img_id):
    return cv2.imread(str(LOCAL / "masks" / f"{img_id}.png"), cv2.IMREAD_GRAYSCALE)


def load_inst(img_id):
    r = load_meta()["by_id"][img_id]
    return render_instances(r["polys"], r["w"], r["h"])


# --------------------------------------------------------------------------
# 3. Augmentasi + praproses (model non-YOLO)
# --------------------------------------------------------------------------
def hsv_jitter(img, rng, hgain=0.015, sgain=0.7, vgain=0.4):
    r = rng.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    x = np.arange(0, 256, dtype=np.int16)
    lut_h = ((x * r[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def augment(img, rng, sem=None, inst_masks=None, size=None):
    """Skala acak, flip horizontal, pad, crop acak size x size, jitter HSV.
    sem: peta kelas (pad 255); inst_masks: list mask biner (pad 0)."""
    size = size or PROTOCOL["imgsz"]
    lo, hi = PROTOCOL["aug_scale"]
    s = rng.uniform(lo, hi)
    h, w = img.shape[:2]
    nw, nh = max(8, round(w * s)), max(8, round(h * s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    if sem is not None:
        sem = cv2.resize(sem, (nw, nh), interpolation=cv2.INTER_NEAREST)
    if inst_masks is not None:
        inst_masks = [cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST) for m in inst_masks]
    if rng.random() < 0.5:
        img = img[:, ::-1]
        sem = sem[:, ::-1] if sem is not None else None
        inst_masks = [m[:, ::-1] for m in inst_masks] if inst_masks is not None else None
    ph, pw = max(size - nh, 0), max(size - nw, 0)
    if ph or pw:
        img = cv2.copyMakeBorder(np.ascontiguousarray(img), 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=PAD_RGB[::-1])
        if sem is not None:
            sem = cv2.copyMakeBorder(np.ascontiguousarray(sem), 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=IGNORE)
        if inst_masks is not None:
            inst_masks = [cv2.copyMakeBorder(np.ascontiguousarray(m), 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
                          for m in inst_masks]
    H, W = img.shape[:2]
    y0, x0 = rng.integers(0, H - size + 1), rng.integers(0, W - size + 1)
    img = np.ascontiguousarray(img[y0:y0 + size, x0:x0 + size])
    if sem is not None:
        sem = np.ascontiguousarray(sem[y0:y0 + size, x0:x0 + size])
    if inst_masks is not None:
        inst_masks = [np.ascontiguousarray(m[y0:y0 + size, x0:x0 + size]) for m in inst_masks]
    img = hsv_jitter(img, rng)
    return img, sem, inst_masks


def pad_to(img, size=None, value=PAD_RGB[::-1]):
    size = size or PROTOCOL["imgsz"]
    h, w = img.shape[:2]
    return cv2.copyMakeBorder(img, 0, size - h, 0, size - w, cv2.BORDER_CONSTANT, value=value)


def to_tensor_norm(img_bgr):
    """BGR uint8 HxWx3 -> torch float CxHxW ter-normalisasi ImageNet."""
    import torch
    x = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def worker_init(worker_id, state=None):
    """Dijalankan di setiap worker DataLoader. Worker forkserver memulai modul dari nol, jadi path dan protokol
    disalin dari proses utama lewat `state`."""
    global ROOT, LOCAL
    import torch
    cv2.setNumThreads(0)
    if state:
        ROOT = Path(state["root"]) if state.get("root") else ROOT
        LOCAL = Path(state["local"]) if state.get("local") else LOCAL
        PROTOCOL.update(state.get("protocol") or {})
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


# --------------------------------------------------------------------------
# 4. Evaluasi seragam
# --------------------------------------------------------------------------
def confusion(pred, gt, n=3):
    k = gt < n
    return np.bincount(n * gt[k].astype(np.int64) + pred[k].astype(np.int64), minlength=n * n).reshape(n, n)


def sem_metrics(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (tp + fp + fn)
        dice = 2 * tp / (2 * tp + fp + fn)
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
    out = dict(mIoU=float(np.nanmean(iou)), mIoU_fg=float(np.nanmean(iou[1:])), mDice=float(np.nanmean(dice)),
               mDice_fg=float(np.nanmean(dice[1:])), pixel_acc=float(tp.sum() / max(cm.sum(), 1)))
    for i, n in enumerate(SEM_NAMES):
        out[f"IoU_{n}"] = float(iou[i])
        out[f"Dice_{n}"] = float(dice[i])
        out[f"Prec_{n}"] = float(prec[i])
        out[f"Rec_{n}"] = float(rec[i])
    return out


def inst_to_sem(inst, h, w, conf=None):
    """List (cls, score, mask) -> peta kelas piksel; skor tinggi menimpa skor rendah."""
    conf = PROTOCOL["sem_conf"] if conf is None else conf
    m = np.zeros((h, w), np.uint8)
    for cls, score, mask in sorted(inst, key=lambda t: t[1]):
        if score >= conf:
            m[mask.astype(bool)] = cls + 1
    return m


def _rle(mask):
    from pycocotools import mask as mu
    r = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
    r["counts"] = r["counts"].decode("ascii")
    return r


def coco_mask_ap(ids, preds):
    """ids: id gambar; preds: id -> list dict(cls, score, rle). GT dari polygon (resolusi 640)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from pycocotools import mask as mu
    gt = dict(images=[], annotations=[], categories=[{"id": i + 1, "name": n} for i, n in enumerate(CLASS_NAMES)])
    aid = 0
    for k, i in enumerate(ids):
        r = load_meta()["by_id"][i]
        gt["images"].append(dict(id=k + 1, width=r["w"], height=r["h"]))
        cls, masks = render_instances(r["polys"], r["w"], r["h"])
        for c, m in zip(cls, masks):
            aid += 1
            rle = _rle(m)
            ys, xs = np.where(m)
            gt["annotations"].append(dict(id=aid, image_id=k + 1, category_id=int(c) + 1, segmentation=rle,
                                          area=float(m.sum()), iscrowd=0,
                                          bbox=[float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1),
                                                float(ys.max() - ys.min() + 1)]))
    dts = []
    for k, i in enumerate(ids):
        for p in preds.get(i, []):
            dts.append(dict(image_id=k + 1, category_id=int(p["cls"]) + 1, segmentation=p["rle"], score=float(p["score"])))
    res = dict(mAP50_95=0.0, mAP50=0.0, mAP75=0.0)
    for n in CLASS_NAMES:
        res[f"AP50_95_{n}"] = res[f"AP50_{n}"] = 0.0
    if not gt["annotations"]:
        return {k: float("nan") for k in res}
    if not dts:
        return res
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO()
        cg.dataset = gt
        cg.createIndex()
        cd = cg.loadRes(dts)
        E = COCOeval(cg, cd, "segm")
        E.params.maxDets = [1, 10, PROTOCOL["max_det"]]
        E.evaluate()
        E.accumulate()
        E.summarize()
    res["mAP50_95"], res["mAP50"], res["mAP75"] = float(E.stats[0]), float(E.stats[1]), float(E.stats[2])
    prec = E.eval["precision"]  # T,R,K,A,M
    for k, n in enumerate(CLASS_NAMES):
        p = prec[:, :, k, 0, -1]
        res[f"AP50_95_{n}"] = float(np.mean(p[p > -1])) if (p > -1).any() else float("nan")
        p50 = prec[0, :, k, 0, -1]
        res[f"AP50_{n}"] = float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else float("nan")
    return res


def predict_all(predict_fn, ids, seg_type):
    """Jalankan prediksi sekali untuk semua gambar uji; simpan matriks konfusi per gambar
    dan (untuk model instance) prediksi RLE. Kembalikan juga latency end-to-end."""
    cms, preds, lat = {}, {}, []
    sync = _cuda_sync()
    for n, i in enumerate(ids):
        img = load_image(i)
        gt = load_sem(i)
        sync()
        t = time.perf_counter()
        out = predict_fn(img)
        sync()
        lat.append((time.perf_counter() - t) * 1000)
        h, w = img.shape[:2]
        if seg_type == "instance":
            inst = out["inst"]
            sem = inst_to_sem(inst, h, w)
            preds[i] = [dict(cls=int(c), score=float(s), rle=_rle(m)) for c, s, m in inst if s >= PROTOCOL["map_conf"]]
        else:
            sem = out["sem"]
        assert sem.shape == gt.shape, f"ukuran prediksi {sem.shape} != GT {gt.shape} ({i})"
        cms[i] = confusion(sem, gt)
    lat_e2e = float(np.median(lat[min(5, len(lat) - 1):])) if lat else float("nan")
    return cms, preds, lat_e2e


def evaluate_targets(cms, preds, seed, fold, seg_type):
    out = {}
    for tgt in DATASETS:
        ids = get_ids(tgt, seed, fold, "test")
        if not ids:
            continue
        cm = sum(cms[i] for i in ids)
        m = sem_metrics(cm)
        m["n_images"] = len(ids)
        if seg_type == "instance":
            m.update(coco_mask_ap(ids, preds))
        out[tgt] = m
    return out


def quick_val_miou(predict_fn, ids, seg_type):
    cm = np.zeros((3, 3), np.int64)
    for i in ids:
        img = load_image(i)
        out = predict_fn(img)
        sem = inst_to_sem(out["inst"], *img.shape[:2]) if seg_type == "instance" else out["sem"]
        cm += confusion(sem, load_sem(i))
    return sem_metrics(cm)["mIoU"]


def _cuda_sync():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except ImportError:
        pass
    return lambda: None


def profile_model(module, forward=None, size=None):
    """Parameter (juta), GFLOPs (torch FlopCounterMode, 1x3x640x640) dan latency forward GPU batch 1."""
    import torch
    size = size or PROTOCOL["imgsz"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    module = module.to(dev).float().eval()
    forward = forward or module
    x = torch.randn(1, 3, size, size, device=dev)
    out = dict(params_M=sum(p.numel() for p in module.parameters()) / 1e6, device=dev)
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            forward(x)
        out["GFLOPs"] = fc.get_total_flops() / 1e9
    except Exception as e:  # noqa
        out["GFLOPs"] = float("nan")
        out["flops_error"] = str(e)[:200]
    sync = _cuda_sync()
    n_w, n_i = (PROTOCOL["lat_warmup"], PROTOCOL["lat_iters"]) if dev == "cuda" else (2, 5)
    t = []
    with torch.no_grad():
        for k in range(n_w + n_i):
            sync()
            t0 = time.perf_counter()
            forward(x)
            sync()
            if k >= n_w:
                t.append((time.perf_counter() - t0) * 1000)
    out["latency_fwd_ms"] = float(np.median(t))
    out["latency_fwd_ms_p90"] = float(np.percentile(t, 90))
    return out


# --------------------------------------------------------------------------
# 5. Runner
# --------------------------------------------------------------------------
class RunContext:
    def __init__(self, model_key, ds, seed, fold, smoke=False):
        self.model_key, self.ds, self.seed, self.fold, self.smoke = model_key, ds, seed, fold, smoke
        self.seg_type = SEG_TYPE[model_key]
        self.train_ids = get_ids(ds, seed, fold, "train")
        self.val_ids = get_ids(ds, seed, fold, "val")
        self.test_ids = get_ids("gabungan", seed, fold, "test")  # uji di semua target
        self.epochs = 1 if smoke else PROTOCOL["epochs"]
        self.batch = PROTOCOL["batch"]
        self.imgsz = PROTOCOL["imgsz"]
        self.ckpt = PROTOCOL["ckpt"]
        self.name = f"{model_key}_{ds}_s{seed}_f{fold}"
        self.workdir = RUNS / self.name
        if self.workdir.exists():
            shutil.rmtree(self.workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        if smoke:
            self.train_ids, self.val_ids = self.train_ids[:16], self.val_ids[:8]
            self.test_ids = (get_ids("primer", seed, fold, "test")[:6] + get_ids("sekunder", seed, fold, "test")[:6])

    def __repr__(self):
        return (f"<{self.name}: train={len(self.train_ids)} val={len(self.val_ids)} "
                f"test(gabungan)={len(self.test_ids)}>")


class Trained:
    """Dikembalikan oleh setiap fungsi train: predict(img_bgr) -> {'sem': HxW} atau {'inst': [(cls,score,mask)]}"""

    def __init__(self, predict, profile_module, profile_forward=None, save=None, history=None, extra=None,
                 native_eval=None):
        self.predict, self.profile_module, self.profile_forward = predict, profile_module, profile_forward
        self.save, self.history, self.extra, self.native_eval = save, history or {}, extra or {}, native_eval


def results_dir(smoke=False):
    return ROOT / ("results_smoke" if smoke else "results")


def result_path(model_key, ds, seed, fold, smoke=False):
    return results_dir(smoke) / model_key / ds / f"s{seed}_f{fold}.json"


def _should_save_weights(policy, seed, fold):
    return policy == "all" or (policy == "seed10_fold0" and seed == SEEDS[0] and fold == 0) or \
        (policy == "seed10" and seed == SEEDS[0])


def _acquire_lock(lock, lock_hours):
    """Kunci atomik (O_EXCL). Kunci basi (> lock_hours) diambil alih."""
    msg = f"{socket.gethostname()} pid{os.getpid()} {os.environ.get('CUDA_VISIBLE_DEVICES', '')} {now()}"
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, msg.encode())
        os.close(fd)
        return True
    except FileExistsError:
        try:
            age = time.time() - lock.stat().st_mtime
        except FileNotFoundError:
            return _acquire_lock(lock, lock_hours)
        if age < lock_hours * 3600:
            return False
        lock.write_text(msg)
        return True


def run_experiments(model_key, train_fn, datasets=None, seeds=None, folds=None, smoke=False,
                    save_weights="seed10_fold0", lock_hours=12, stop_on_error=False, deadline=None):
    """Loop seed -> dataset -> fold. Run yang sudah punya JSON hasil dilewati (resume aman).
    Beberapa sesi/GPU boleh jalan bersamaan pada folder yang sama: run yang sedang dikerjakan dikunci (.lock).
    deadline: waktu (time.time()) setelah itu tidak memulai run baru (untuk batas 12 jam Kaggle)."""
    datasets = datasets or DATASETS
    seeds = seeds or SEEDS
    folds = FOLDS if folds is None else folds
    plan = [(s, d, f) for s in seeds for d in datasets for f in folds]
    done = sum(result_path(model_key, d, s, f, smoke).exists() for s, d, f in plan)
    print(f"== {model_key}: {len(plan)} run direncanakan, {done} sudah selesai, sisa {len(plan) - done}")
    t_start = time.time()
    n_new = 0
    for k, (seed, ds, fold) in enumerate(plan):
        out = result_path(model_key, ds, seed, fold, smoke)
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if deadline is not None:
            est = (time.time() - t_start) / n_new if n_new else 0
            if time.time() + est > deadline:
                print(f"   berhenti: batas waktu sesi tercapai (perkiraan {est / 60:.0f} mnt/run).")
                break
        lock = out.with_suffix(".lock")
        if not _acquire_lock(lock, lock_hours):
            try:
                who = lock.read_text().strip()
            except Exception:
                who = "?"
            print(f"   lewati {model_key}/{out.parent.name}/{out.name}: sedang dikerjakan sesi lain ({who})")
            continue
        try:
            seed_everything(seed)
            ctx = RunContext(model_key, ds, seed, fold, smoke)
            print(f"\n[{k + 1}/{len(plan)}] {now()} {ctx}")
            t0 = time.time()
            tr = train_fn(ctx)
            train_time = time.time() - t0
            t1 = time.time()
            cms, preds, lat_e2e = predict_all(tr.predict, ctx.test_ids, ctx.seg_type)
            metrics = evaluate_targets(cms, preds, seed, fold, ctx.seg_type) if not smoke else \
                {"smoke": sem_metrics(sum(cms.values()))}
            eff = profile_model(tr.profile_module, tr.profile_forward)
            eff["latency_e2e_ms"] = lat_e2e
            native = tr.native_eval() if (tr.native_eval and not smoke) else {}
            res = dict(model=model_key, family=FAMILY[model_key], seg_type=ctx.seg_type, train_ds=ds, seed=seed,
                       fold=fold, n_train=len(ctx.train_ids), n_val=len(ctx.val_ids),
                       protocol={**PROTOCOL, "epochs": ctx.epochs}, split_version=SPLIT_VERSION,
                       metrics=metrics, efficiency=eff, native=native, history=tr.history, extra=tr.extra,
                       train_time_s=train_time, eval_time_s=time.time() - t1, env=env_info(), finished=now())
            if tr.save and _should_save_weights(save_weights, seed, fold) and not smoke:
                wdir = ROOT / "weights" / model_key / ds
                wdir.mkdir(parents=True, exist_ok=True)
                res["weights"] = str(tr.save(wdir / f"s{seed}_f{fold}"))
            tmp = out.with_suffix(".tmp")
            json.dump(_jsonable(res), open(tmp, "w"), indent=1)
            tmp.replace(out)
            n_new += 1
            m = metrics.get(ds) or metrics.get("smoke")
            extra = f" mAP50-95={m['mAP50_95']:.4f}" if "mAP50_95" in m else ""
            el = time.time() - t_start
            print(f"   OK {ctx.name}: mIoU={m['mIoU']:.4f} mDice={m['mDice']:.4f}{extra} | latih {train_time / 60:.1f} mnt"
                  f" | rata-rata {el / n_new / 60:.1f} mnt/run")
        except Exception:
            tb = traceback.format_exc()
            print(tb)
            (out.with_suffix(".error.txt")).write_text(f"{now()}\n{tb}")
            if stop_on_error:
                raise
        finally:
            if lock.exists():
                lock.unlink()
            _free_memory()
            shutil.rmtree(RUNS / f"{model_key}_{ds}_s{seed}_f{fold}", ignore_errors=True)
    print(f"== {model_key}: selesai sesi ini, {n_new} run baru.")


def _free_memory():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, Path):
        return str(o)
    return o


def progress(model_keys=None, smoke=False):
    """Tabel progres: jumlah run selesai per model x dataset."""
    import pandas as pd
    model_keys = model_keys or list(FAMILY)
    rows = []
    for mk in model_keys:
        for ds in DATASETS:
            n = sum(result_path(mk, ds, s, f, smoke).exists() for s in SEEDS for f in FOLDS)
            err = len(list((results_dir(smoke) / mk / ds).glob("*.error.txt"))) if (results_dir(smoke) / mk / ds).exists() else 0
            rows.append(dict(model=mk, dataset=ds, selesai=n, dari=len(SEEDS) * len(FOLDS), error_file=err))
    return pd.DataFrame(rows).pivot(index="model", columns="dataset", values="selesai")


def load_results(smoke=False):
    """Semua JSON hasil -> DataFrame panjang (1 baris = 1 run x 1 target uji)."""
    import pandas as pd
    rows = []
    for p in sorted(results_dir(smoke).glob("*/*/*.json")):
        r = json.load(open(p))
        base = dict(model=r["model"], family=r["family"], seg_type=r["seg_type"], train_ds=r["train_ds"],
                    seed=r["seed"], fold=r["fold"], n_train=r.get("n_train"), n_val=r.get("n_val"),
                    train_time_s=r.get("train_time_s"),
                    gpu=r.get("env", {}).get("gpu"))
        base.update({k: v for k, v in r.get("efficiency", {}).items() if not isinstance(v, str)})
        for k, v in (r.get("native") or {}).items():
            if isinstance(v, (int, float)):
                base[f"native_{k}"] = v
        for tgt, m in r["metrics"].items():
            rows.append(dict(base, test_ds=tgt, **m))
    return pd.DataFrame(rows)


def quick_summary(model_keys, smoke=False, metrics=("mIoU", "mIoU_fg", "mDice", "mAP50_95")):
    """Rata-rata ± sd per model x dataset latih (uji pada dataset yang sama)."""
    df = load_results(smoke)
    if df.empty:
        print("Belum ada hasil.")
        return df
    df = df[df.model.isin(model_keys) & (df.train_ds == df.test_ds)]
    cols = [m for m in metrics if m in df]
    g = df.groupby(["model", "train_ds"])[cols]
    out = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)
    out["runs"] = g.size()
    return out


def get_train_fn(model_key):
    """Fungsi training untuk model_key (dipakai worker.py / notebook Kaggle)."""
    return _model_module(model_key).make_train_fn(model_key)


def _model_module(model_key):
    if model_key.startswith("yolo"):
        import models_yolo as M
    elif model_key in ("maskrcnn_r50", "mask2former_swint"):
        import models_instance as M
    else:
        import models_semantic as M
    return M


def load_trained(model_key, path):
    """Bangun ulang model dari bobot tersimpan -> Trained (predict + modul untuk profil)."""
    return _model_module(model_key).load_trained(model_key, path)


def profile_saved(model_keys=None, ds="gabungan", seed=None, fold=0, n_images=None):
    """Ukur ulang efisiensi SEMUA model di GPU yang sama, memakai bobot weights/<model>/<ds>/s<seed>_f<fold>.*.

    Per model: params, GFLOPs, latency forward (batch 1, median), dan latency end-to-end (median per gambar uji,
    praproses + model + pascaproses). mIoU pada fold uji yang sama ikut dihitung untuk memastikan bobot termuat
    dengan benar (harus sama/mendekati nilai di JSON hasil). Mengembalikan DataFrame satu baris per model.
    """
    import pandas as pd
    seed = SEEDS[0] if seed is None else seed
    model_keys = model_keys or list(FAMILY)
    ids = get_ids(ds, seed, fold, "test")
    if n_images:
        ids = ids[:n_images]
    rows = []
    for mk in model_keys:
        w = [p for p in (ROOT / "weights" / mk / ds).glob(f"s{seed}_f{fold}.*") if p.suffix in (".pt", ".pth")]
        if not w:
            print(f"   lewati {mk}: bobot weights/{mk}/{ds}/s{seed}_f{fold}.* tidak ada")
            continue
        print(f"{now()}  {mk} ...", flush=True)
        tr = None
        try:
            tr = load_trained(mk, w[0])
            eff = profile_model(tr.profile_module, tr.profile_forward)
            cms, _, lat_e2e = predict_all(tr.predict, ids, SEG_TYPE[mk])
            m = sem_metrics(sum(cms.values()))
            ref = result_path(mk, ds, seed, fold)
            ref_miou = json.load(open(ref))["metrics"][ds]["mIoU"] if ref.exists() else float("nan")
            rows.append(dict(model=mk, family=FAMILY[mk], gpu=gpu_info()["gpu"], n_images=len(ids),
                             **{k: v for k, v in eff.items() if not isinstance(v, str)},
                             latency_e2e_ms=lat_e2e, mIoU_cek=m["mIoU"], mIoU_json=ref_miou))
            print(f"   fwd {eff['latency_fwd_ms']:.1f} ms | e2e {lat_e2e:.1f} ms | mIoU {m['mIoU']:.4f} "
                  f"(JSON {ref_miou:.4f})", flush=True)
        except Exception as e:  # satu model gagal tidak menghentikan yang lain
            print(f"   GAGAL {mk}: {type(e).__name__}: {e}", flush=True)
        finally:
            del tr
            _free_memory()
    return pd.DataFrame(rows)


_RES_RE = re.compile(r"((?:results|weights)/[^/]+/[^/]+/s\d+_f\d+\.(?:json|pt|pth))$")


def import_results(src, overwrite=False):
    """Gabungkan hasil dari platform lain ke ROOT. src boleh berupa folder (dicari rekursif) atau file .zip
    hasil export_results(). Run yang sudah ada tidak ditimpa. Kembalikan jumlah file yang disalin."""
    src = Path(src)
    if not src.exists():
        print(f"import_results: {src} tidak ada")
        return 0
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
    n = 0
    for f in files:
        if f.suffix == ".zip":
            try:
                with zipfile.ZipFile(f) as z:
                    for name in z.namelist():
                        m = _RES_RE.search(name)
                        if m and (overwrite or not (ROOT / m.group(1)).exists()):
                            dst = ROOT / m.group(1)
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            dst.write_bytes(z.read(name))
                            n += 1
            except zipfile.BadZipFile:
                pass
            continue
        m = _RES_RE.search(f.as_posix())
        if not m:
            continue
        dst = ROOT / m.group(1)
        if dst.resolve() == f.resolve() or (dst.exists() and not overwrite):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
        n += 1
    print(f"import_results({src}): {n} file baru disalin ke {ROOT}")
    return n


def export_results(dst_zip=None):
    """Zip results/ + weights/ (untuk dipindah dari Kaggle ke Drive)."""
    dst_zip = Path(dst_zip or ROOT.parent / f"hasil_{platform()}_{_dt.datetime.now():%Y%m%d_%H%M}.zip")
    with zipfile.ZipFile(dst_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ["results", "weights"]:
            for f in sorted((ROOT / sub).rglob("*")):
                if f.is_file() and f.suffix in (".json", ".pt", ".pth"):
                    z.write(f, f.relative_to(ROOT))
    print(f"Hasil diekspor ke {dst_zip} ({dst_zip.stat().st_size / 1e6:.1f} MB)")
    return dst_zip
