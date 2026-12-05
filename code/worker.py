"""Satu proses training per GPU (dipakai notebook Kaggle untuk memakai 2 GPU T4 sekaligus).

    CUDA_VISIBLE_DEVICES=1 python worker.py --config /kaggle/working/jambuin_job.json

Semua worker membaca rencana yang sama; kunci atomik (.lock) membuat setiap run hanya dikerjakan satu GPU.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jambuin_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    C.setup(cfg["root"], cfg["local"], cfg["runs"] + f"_gpu{os.environ.get('CUDA_VISIBLE_DEVICES', '0')}",
            data_src=cfg.get("data_src"))
    if cfg.get("yolo_aug"):
        C.PROTOCOL["yolo_aug"] = cfg["yolo_aug"]
    print(f"worker GPU={os.environ.get('CUDA_VISIBLE_DEVICES')} mulai {C.now()}", flush=True)
    for mk in cfg["models"]:
        if cfg.get("deadline") and time.time() > cfg["deadline"]:
            break
        C.run_experiments(mk, C.get_train_fn(mk), cfg["datasets"], cfg["seeds"], cfg["folds"],
                          smoke=cfg.get("smoke", False), save_weights=cfg.get("save_weights", "seed10_fold0"),
                          deadline=cfg.get("deadline"))
    print(f"worker GPU={os.environ.get('CUDA_VISIBLE_DEVICES')} selesai {C.now()}", flush=True)


if __name__ == "__main__":
    main()
