"""Family YOLO: YOLOv8-Seg, YOLO11-Seg, YOLO26-Seg (Ultralytics)."""
from __future__ import annotations

import copy
import os
import shutil
from pathlib import Path

import numpy as np

import jambuin_common as C

WEIGHTS = {
    "yolov8n": "yolov8n-seg", "yolov8s": "yolov8s-seg",
    "yolo11n": "yolo11n-seg", "yolo11s": "yolo11s-seg",
    "yolo26n": "yolo26n-seg", "yolo26s": "yolo26s-seg",
}

# augmentasi 'matched': mendekati augmentasi model non-YOLO (skala 0.5-1.5, flip, HSV, tanpa mosaic)
MATCHED_AUG = dict(mosaic=0.0, mixup=0.0, copy_paste=0.0, close_mosaic=0, scale=0.5, translate=0.1,
                   degrees=0.0, shear=0.0, perspective=0.0, fliplr=0.5, flipud=0.0,
                   hsv_h=0.015, hsv_s=0.7, hsv_v=0.4)


def _write_yaml(ctx, name, train_ids, val_ids):
    d = ctx.workdir / "data"
    d.mkdir(parents=True, exist_ok=True)
    tr, va = d / f"{name}_train.txt", d / f"{name}_val.txt"
    tr.write_text("\n".join(str(C.img_path(i)) for i in train_ids) + "\n")
    va.write_text("\n".join(str(C.img_path(i)) for i in val_ids) + "\n")
    y = d / f"{name}.yaml"
    y.write_text(f"path: {C.LOCAL}\ntrain: {tr}\nval: {va}\nnames:\n  0: sehat\n  1: tidak_sehat\n")
    return y


def predictor_yolo(net, imgsz, dev):
    def predict(img):
        r = net.predict(img, imgsz=imgsz, conf=C.PROTOCOL["map_conf"], iou=0.7, max_det=C.PROTOCOL["max_det"],
                        retina_masks=True, verbose=False, device=dev)[0]
        h, w = img.shape[:2]
        inst = []
        if r.masks is not None and len(r.boxes):
            masks = r.masks.data.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            conf = r.boxes.conf.cpu().numpy()
            for c, s, m in zip(cls, conf, masks):
                if m.shape != (h, w):
                    import cv2
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                inst.append((int(c), float(s), (m > 0.5).astype(np.uint8)))
        return {"inst": inst}
    return predict


def _frozen(net):
    module = copy.deepcopy(net.model).float().eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def load_trained(model_key, path):
    """Muat bobot tersimpan (weights/.../s10_f0.pt) untuk profil ulang latency."""
    from ultralytics import YOLO
    net = YOLO(str(path))
    dev = 0 if _cuda() else "cpu"
    return C.Trained(predictor_yolo(net, C.PROTOCOL["imgsz"], dev), _frozen(net))


def make_train_fn(model_key):
    base = WEIGHTS[model_key]

    def train(ctx):
        from ultralytics import YOLO
        no_pre = os.environ.get("JAMBUIN_NO_PRETRAINED") == "1"  # hanya untuk uji kode offline
        model = YOLO(f"{base}.yaml" if no_pre else f"{base}.pt")
        data = _write_yaml(ctx, "trainval", ctx.train_ids, ctx.val_ids)
        aug = MATCHED_AUG if C.PROTOCOL["yolo_aug"] == "matched" else {}
        model.train(data=str(data), imgsz=ctx.imgsz, epochs=ctx.epochs, batch=ctx.batch, seed=ctx.seed,
                    deterministic=True, patience=max(ctx.epochs, 1), project=str(ctx.workdir), name="train",
                    exist_ok=True, workers=C.n_workers(), plots=False, verbose=False, pretrained=not no_pre,
                    device=0 if _cuda() else "cpu", amp=_cuda(), val=True, cache=False, **aug)
        save_dir = Path(model.trainer.save_dir)
        ckpt = save_dir / "weights" / ("best.pt" if ctx.ckpt == "best_val" else "last.pt")
        if not ckpt.exists():
            ckpt = save_dir / "weights" / "last.pt"
        net = YOLO(str(ckpt))
        hist = _read_history(save_dir / "results.csv")
        dev = 0 if _cuda() else "cpu"

        predict = predictor_yolo(net, ctx.imgsz, dev)

        def native_eval():
            """Metrik bawaan Ultralytics pada fold uji (pembanding log lama)."""
            out = {}
            for tgt in C.DATASETS:
                ids = C.get_ids(tgt, ctx.seed, ctx.fold, "test")
                if not ids:
                    continue
                y = _write_yaml(ctx, f"test_{tgt}", ctx.train_ids[:1], ids)
                m = net.val(data=str(y), split="val", imgsz=ctx.imgsz, batch=ctx.batch, plots=False, verbose=False,
                            device=dev, project=str(ctx.workdir), name=f"val_{tgt}", exist_ok=True)
                out[f"{tgt}_seg_mAP50"] = float(m.seg.map50)
                out[f"{tgt}_seg_mAP50_95"] = float(m.seg.map)
                out[f"{tgt}_box_mAP50"] = float(m.box.map50)
                out[f"{tgt}_box_mAP50_95"] = float(m.box.map)
            return out

        def save(dst):
            dst = Path(str(dst) + ".pt")
            shutil.copy(ckpt, dst)
            return dst

        return C.Trained(predict, _frozen(net), save=save, history=hist, native_eval=native_eval,
                         extra=dict(weights_init=f"{base}.pt", ckpt=ckpt.name, yolo_aug=C.PROTOCOL["yolo_aug"],
                                    recipe="Ultralytics default (SGD/AdamW auto, lr0 default), nbs=64"))

    return train


def _cuda():
    import torch
    return torch.cuda.is_available()


def _read_history(csv):
    try:
        import pandas as pd
        df = pd.read_csv(csv)
        df.columns = [c.strip() for c in df.columns]
        keep = [c for c in df.columns if any(k in c for k in ["epoch", "loss", "mAP50"])]
        return df[keep].to_dict(orient="list")
    except Exception:
        return {}
