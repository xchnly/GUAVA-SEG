"""Model instance segmentation non-YOLO: Mask R-CNN (ResNet50-FPN, torchvision) dan Mask2Former (Swin-T, HuggingFace).

Keduanya memakai augmentasi, data, input 640, batch efektif 8, dan 100 epoch yang sama dengan
model semantic. Optimizer mengikuti resep baku tiap arsitektur (tercatat di hasil JSON):
  Mask R-CNN : SGD momentum 0.9, lr 0.01 (aturan linear 0.02 @ batch 16), wd 1e-4,
               warmup lalu turun x0.1 pada 67% dan 89% iterasi (proporsi jadwal 1x Detectron2)
  Mask2Former: AdamW lr 1e-4, wd 0.05, lr backbone x0.1, warmup lalu poly(0.9),
               clipping gradien full-model 0.01
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import jambuin_common as C
from models_semantic import amp_dtype, phys_batch, lr_lambda_factory

M2F_CKPT = "facebook/mask2former-swin-tiny-coco-instance"


# ------------------------------------------------------------------ data
class InstDataset(torch.utils.data.Dataset):
    def __init__(self, ids, train):
        self.ids, self.train = list(ids), train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        i = self.ids[k]
        img = C.load_image(i)
        cls, masks = C.load_inst(i)
        if self.train:
            img, _, masks = C.augment(img, np.random.default_rng(np.random.randint(1 << 31)), inst_masks=masks)
        else:
            img = C.pad_to(img)
            masks = [C.pad_to(m, value=0) for m in masks]
        keep = [j for j, m in enumerate(masks) if m.sum() >= 16]
        cls = cls[keep] if len(cls) else cls
        masks = np.stack([masks[j] for j in keep]) if keep else np.zeros((0,) + img.shape[:2], np.uint8)
        return img, cls.astype(np.int64), masks


def collate(b):
    return tuple(zip(*b))


def make_loader(ids, batch, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(InstDataset(ids, True), batch_size=batch, shuffle=True, drop_last=len(ids) > batch,
                                       collate_fn=collate, generator=g, **C.loader_kwargs())


def masks_to_boxes(masks):
    if len(masks) == 0:
        return torch.zeros((0, 4), dtype=torch.float32)
    out = []
    for m in masks:
        ys, xs = np.where(m)
        out.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return torch.tensor(out, dtype=torch.float32)


# ------------------------------------------------------------------ Mask R-CNN
def build_maskrcnn(pretrained=True):
    import torchvision
    from torchvision.models.detection import maskrcnn_resnet50_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    m = maskrcnn_resnet50_fpn(weights="DEFAULT" if pretrained else None, weights_backbone=None,
                              min_size=C.PROTOCOL["imgsz"], max_size=C.PROTOCOL["imgsz"],
                              box_score_thresh=C.PROTOCOL["map_conf"], box_detections_per_img=C.PROTOCOL["max_det"])
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 3)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 3)
    return m


class MaskRCNNProfile(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m([x[0] * 0.5 + 0.5])


def _img_to_rcnn(img):
    return torch.from_numpy(np.ascontiguousarray(img[:, :, ::-1].transpose(2, 0, 1))).float() / 255.0


def predictor_maskrcnn(model, dev):
    @torch.no_grad()
    def predict(img):
        model.eval()
        x = _img_to_rcnn(img).to(dev)
        o = model([x])[0]
        h, w = img.shape[:2]
        inst = []
        masks = (o["masks"][:, 0] > C.PROTOCOL["mask_thr"]).cpu().numpy().astype(np.uint8)
        for c, s, m in zip(o["labels"].cpu().numpy(), o["scores"].cpu().numpy(), masks):
            if c >= 1:
                inst.append((int(c) - 1, float(s), m[:h, :w]))
        return {"inst": inst}
    return predict


def train_maskrcnn(ctx):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_maskrcnn(pretrained=os.environ.get("JAMBUIN_NO_PRETRAINED") != "1").to(dev)
    pb, accum = phys_batch("maskrcnn_r50", ctx.batch)
    loader = make_loader(ctx.train_ids, pb, ctx.seed)
    spe = max(1, len(loader) // accum)
    total = spe * ctx.epochs
    params = [p for p in model.parameters() if p.requires_grad]
    lr = 0.02 * ctx.batch / 16
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total, min(500, spe * 2), "step",
                                                                     milestones=(int(total * 0.67), int(total * 0.89))))
    dt = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)

    predict = predictor_maskrcnn(model, dev)

    hist = dict(epoch=[], loss=[], val_epoch=[], val_mIoU=[])
    best = (-1, None)
    for ep in range(ctx.epochs):
        model.train()
        losses, t = [], time.time()
        opt.zero_grad(set_to_none=True)
        for k, (imgs, clss, masks) in enumerate(loader):
            xs = [_img_to_rcnn(im).to(dev) for im in imgs]
            tg = [dict(boxes=masks_to_boxes(m).to(dev), labels=torch.as_tensor(c + 1, dtype=torch.int64).to(dev),
                       masks=torch.as_tensor(m, dtype=torch.uint8).to(dev)) for c, m in zip(clss, masks)]
            with torch.autocast(device_type=dev.type, dtype=dt or torch.float32, enabled=dt is not None):
                ld = model(xs, tg)
                loss = sum(ld.values()) / accum
            if not torch.isfinite(loss):
                print("   peringatan: loss tidak finite, batch dilewati")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            losses.append(loss.item() * accum)
            if (k + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        hist["epoch"].append(ep + 1)
        hist["loss"].append(float(np.mean(losses)) if losses else float("nan"))
        if (ep + 1) % C.PROTOCOL["val_every"] == 0 or ep + 1 == ctx.epochs:
            v = C.quick_val_miou(predict, ctx.val_ids, "instance")
            hist["val_epoch"].append(ep + 1)
            hist["val_mIoU"].append(v)
            if ctx.ckpt == "best_val" and v > best[0]:
                best = (v, {k_: t_.detach().cpu().clone() for k_, t_ in model.state_dict().items()})
            print(f"   epoch {ep + 1}/{ctx.epochs} loss={hist['loss'][-1]:.4f} val_mIoU={v:.4f} ({time.time() - t:.0f}s/ep)")
    if ctx.ckpt == "best_val" and best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()

    def save(dst):
        dst = Path(str(dst) + ".pth")
        torch.save(model.state_dict(), dst)
        return dst

    return C.Trained(predict, model, profile_forward=MaskRCNNProfile(model), save=save, history=hist,
                     extra=dict(init="torchvision maskrcnn_resnet50_fpn COCO", phys_batch=pb, accum=accum,
                                recipe=dict(optimizer="SGD", lr=lr, momentum=0.9, weight_decay=1e-4,
                                            schedule="warmup + step x0.1 @67%,89%", grad_clip=10.0)))


# ------------------------------------------------------------------ Mask2Former
def build_mask2former(pretrained=True):
    from transformers import Mask2FormerConfig, Mask2FormerForUniversalSegmentation
    id2label = {0: "sehat", 1: "tidak_sehat"}
    if pretrained:
        return Mask2FormerForUniversalSegmentation.from_pretrained(
            M2F_CKPT, id2label=id2label, label2id={v: k for k, v in id2label.items()}, ignore_mismatched_sizes=True)
    from transformers import SwinConfig
    bb = SwinConfig(embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7,
                    out_features=["stage1", "stage2", "stage3", "stage4"])
    cfg = Mask2FormerConfig(backbone_config=bb, id2label=id2label, label2id={v: k for k, v in id2label.items()})
    return Mask2FormerForUniversalSegmentation(cfg)


class M2FProfile(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(pixel_values=x)


def m2f_postprocess(out, h, w, size):
    """Sama dengan post_process_instance_segmentation (Detectron2/HF): top-k query x kelas,
    skor = prob kelas x rata-rata prob mask di dalam mask."""
    logits = out.class_queries_logits[0].float()           # Q, C+1
    mlog = out.masks_queries_logits[0].float()              # Q, h/4, w/4
    Q, C1 = logits.shape
    scores = logits.softmax(-1)[:, :-1]
    k = min(C.PROTOCOL["max_det"], scores.numel())
    top, idx = scores.flatten().topk(k)
    labels = idx % (C1 - 1)
    qi = idx // (C1 - 1)
    m = F.interpolate(mlog[qi][None], size=(size, size), mode="bilinear", align_corners=False)[0][:, :h, :w].sigmoid()
    binm = (m > C.PROTOCOL["mask_thr"]).float()
    mscore = (m * binm).flatten(1).sum(1) / (binm.flatten(1).sum(1) + 1e-6)
    final = top * mscore
    binm = binm.byte().cpu().numpy()
    return [(int(c), float(s), b) for c, s, b in zip(labels.cpu().numpy(), final.cpu().numpy(), binm) if b.any()]


def train_mask2former(ctx):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mask2former(pretrained=os.environ.get("JAMBUIN_NO_PRETRAINED") != "1").to(dev)
    pb, accum = phys_batch("mask2former_swint", ctx.batch)
    loader = make_loader(ctx.train_ids, pb, ctx.seed)
    spe = max(1, len(loader) // accum)
    total = spe * ctx.epochs
    bb = [p for n, p in model.named_parameters() if "pixel_level_module.encoder" in n]
    bb_ids = {id(p) for p in bb}
    rest = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.AdamW([dict(params=bb, lr=1e-5), dict(params=rest, lr=1e-4)], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total, min(500, spe * 2), "poly", 0.9))
    dt = amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)
    size = ctx.imgsz

    @torch.no_grad()
    def predict(img):
        model.eval()
        h, w = img.shape[:2]
        x = C.to_tensor_norm(C.pad_to(img))[None].to(dev)
        pm = torch.zeros((1, size, size), dtype=torch.long, device=dev)
        pm[:, :h, :w] = 1
        with torch.autocast(device_type=dev.type, dtype=dt or torch.float32, enabled=dt is not None):
            out = model(pixel_values=x, pixel_mask=pm)
        return {"inst": m2f_postprocess(out, h, w, size)}

    hist = dict(epoch=[], loss=[], val_epoch=[], val_mIoU=[])
    best = (-1, None)
    for ep in range(ctx.epochs):
        model.train()
        losses, t = [], time.time()
        opt.zero_grad(set_to_none=True)
        for k, (imgs, clss, masks) in enumerate(loader):
            x = torch.stack([C.to_tensor_norm(im) for im in imgs]).to(dev)
            ml = [torch.as_tensor(m, dtype=torch.float32, device=dev) for m in masks]
            cl = [torch.as_tensor(c, dtype=torch.long, device=dev) for c in clss]
            with torch.autocast(device_type=dev.type, dtype=dt or torch.float32, enabled=dt is not None):
                out = model(pixel_values=x, mask_labels=ml, class_labels=cl)
                loss = out.loss / accum
            if not torch.isfinite(loss):
                print("   peringatan: loss tidak finite, batch dilewati")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            losses.append(loss.item() * accum)
            if (k + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        hist["epoch"].append(ep + 1)
        hist["loss"].append(float(np.mean(losses)) if losses else float("nan"))
        if (ep + 1) % C.PROTOCOL["val_every"] == 0 or ep + 1 == ctx.epochs:
            v = C.quick_val_miou(predict, ctx.val_ids, "instance")
            hist["val_epoch"].append(ep + 1)
            hist["val_mIoU"].append(v)
            if ctx.ckpt == "best_val" and v > best[0]:
                best = (v, {k_: t_.detach().cpu().clone() for k_, t_ in model.state_dict().items()})
            print(f"   epoch {ep + 1}/{ctx.epochs} loss={hist['loss'][-1]:.4f} val_mIoU={v:.4f} ({time.time() - t:.0f}s/ep)")
    if ctx.ckpt == "best_val" and best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()

    def save(dst):
        dst = Path(str(dst) + ".pth")
        torch.save(model.state_dict(), dst)
        return dst

    return C.Trained(predict, model, profile_forward=M2FProfile(model), save=save, history=hist,
                     extra=dict(init=f"{M2F_CKPT} (COCO instance)", phys_batch=pb, accum=accum,
                                recipe=dict(optimizer="AdamW", lr=1e-4, backbone_lr=1e-5, weight_decay=0.05,
                                            schedule="warmup + poly(0.9)", grad_clip=0.01)))


def load_trained(model_key, path):
    """Muat bobot tersimpan (weights/.../s10_f0.pth) untuk profil ulang latency."""
    if model_key != "maskrcnn_r50":
        raise NotImplementedError(f"load_trained belum mendukung {model_key}")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_maskrcnn(pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.to(dev).eval()
    return C.Trained(predictor_maskrcnn(model, dev), model, profile_forward=MaskRCNNProfile(model))


def make_train_fn(model_key):
    return {"maskrcnn_r50": train_maskrcnn, "mask2former_swint": train_mask2former}[model_key]
