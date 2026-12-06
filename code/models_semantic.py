"""Model semantic segmentation: DeepLabV3+ (MobileNetV2), U-Net (ResNet34), SegFormer (MiT-B0), SegNeXt (MSCAN-T).

Keempatnya dilatih dengan SATU resep yang sama (fair):
  AdamW lr 1e-4, weight decay 0.01, warmup linear 1 epoch lalu poly (power 1.0),
  loss cross-entropy (ignore padding), batch efektif 8, 100 epoch, input crop 640,
  augmentasi skala 0.5-1.5 + flip horizontal + jitter HSV, AMP.
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import jambuin_common as C

RECIPE = dict(optimizer="AdamW", lr=1e-4, weight_decay=0.01, schedule="warmup 1 epoch + poly(1.0)",
              loss="cross-entropy", aug="scale 0.5-1.5, hflip, HSV, crop 640")


# ------------------------------------------------------------------ model builder
class HFSegformer(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b0", num_labels=num_classes)
        else:
            cfg = SegformerConfig(num_labels=num_classes)  # konfigurasi default = MiT-B0
            self.net = SegformerForSemanticSegmentation(cfg)

    def forward(self, x):
        out = self.net(pixel_values=x).logits
        return F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)


def build(model_key, pretrained=True):
    if model_key == "deeplabv3p_mnv2":
        import segmentation_models_pytorch as smp
        return smp.DeepLabV3Plus("mobilenet_v2", encoder_weights="imagenet" if pretrained else None, classes=3), \
            "encoder MobileNetV2 ImageNet (smp)"
    if model_key == "unet_r34":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, classes=3), \
            "encoder ResNet34 ImageNet (smp)"
    if model_key == "segformer_b0":
        return HFSegformer(3, pretrained), "nvidia/mit-b0 ImageNet-1k (HuggingFace)"
    if model_key == "segnext_t":
        from segnext import SegNeXtT, load_mscan_t_pretrained, MSCAN_T_URL
        m = SegNeXtT(3)
        if pretrained:
            local = C.ROOT / "pretrained" / "mscan_t.pth" if C.ROOT else None
            load_mscan_t_pretrained(m, str(local) if local and local.exists() else MSCAN_T_URL)
        return m, "MSCAN-T ImageNet-1k (OpenMMLab)"
    raise KeyError(model_key)


# ------------------------------------------------------------------ data
class SemDataset(torch.utils.data.Dataset):
    def __init__(self, ids, train):
        self.ids, self.train = list(ids), train

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        i = self.ids[k]
        img, sem = C.load_image(i), C.load_sem(i)
        if self.train:
            img, sem, _ = C.augment(img, np.random.default_rng(np.random.randint(1 << 31)), sem=sem)
        else:
            img, sem = C.pad_to(img), C.pad_to(sem, value=C.IGNORE)
        return C.to_tensor_norm(img), torch.from_numpy(sem.astype(np.int64))


def make_loader(ids, batch, train, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(SemDataset(ids, train), batch_size=batch, shuffle=train, drop_last=train and len(ids) > batch,
                                       pin_memory=True, generator=g, **C.loader_kwargs())


# ------------------------------------------------------------------ utilitas training (dipakai juga oleh model instance)
def amp_dtype():
    if not torch.cuda.is_available():
        return None
    # bf16 hanya di GPU yang mendukungnya secara native (Ampere+, compute capability >= 8: A100, L4, RTX 30/40/50).
    # Di T4/V100 (sm_75/70) torch.cuda.is_bf16_supported() bisa bernilai True lewat EMULASI yang sangat lambat
    # (~10-20x), jadi di sana pakai fp16 + GradScaler.
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def phys_batch(model_key, batch):
    """Batch fisik per langkah; sisanya akumulasi gradien sehingga batch efektif tetap sama."""
    if not torch.cuda.is_available():
        return min(batch, 2), max(1, batch // 2)
    mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    heavy = {"mask2former_swint": 24, "maskrcnn_r50": 14, "unet_r34": 12}
    if mem < heavy.get(model_key, 0):
        return batch // 2, 2
    return batch, 1


def lr_lambda_factory(total, warmup, kind="poly", power=1.0, milestones=()):
    def f(it):
        if it < warmup:
            return 0.001 + (1 - 0.001) * it / max(1, warmup)
        if kind == "poly":
            return max(0.0, (1 - (it - warmup) / max(1, total - warmup))) ** power
        return 0.1 ** sum(it >= m for m in milestones)
    return f


def predictor_semantic(model, dev):
    @torch.no_grad()
    def predict(img):
        model.eval()
        h, w = img.shape[:2]
        x = C.to_tensor_norm(C.pad_to(img))[None].to(dev)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype() or torch.float32, enabled=amp_dtype() is not None):
            logits = model(x)
        return {"sem": logits[0, :, :h, :w].argmax(0).byte().cpu().numpy()}
    return predict


def load_trained(model_key, path):
    """Muat bobot tersimpan (weights/.../s10_f0.pth) untuk profil ulang latency."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = build(model_key, pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.to(dev).eval()
    return C.Trained(predictor_semantic(model, dev), model)


# ------------------------------------------------------------------ trainer
def make_train_fn(model_key):
    def train(ctx):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        no_pre = os.environ.get("JAMBUIN_NO_PRETRAINED") == "1"
        model, init_desc = build(model_key, pretrained=not no_pre)
        model.to(dev)
        pb, accum = phys_batch(model_key, ctx.batch)
        loader = make_loader(ctx.train_ids, pb, True, ctx.seed)
        steps_per_epoch = max(1, len(loader) // accum)
        total = steps_per_epoch * ctx.epochs
        opt = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total, steps_per_epoch, "poly", 1.0))
        dt = amp_dtype()
        scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)
        crit = nn.CrossEntropyLoss(ignore_index=C.IGNORE)
        predict = predictor_semantic(model, dev)
        hist = dict(epoch=[], loss=[], val_epoch=[], val_mIoU=[])
        best = (-1, None)
        step = 0
        for ep in range(ctx.epochs):
            model.train()
            t, losses = time.time(), []
            opt.zero_grad(set_to_none=True)
            for k, (x, y) in enumerate(loader):
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                with torch.autocast(device_type=dev.type, dtype=dt or torch.float32, enabled=dt is not None):
                    loss = crit(model(x).float(), y) / accum
                scaler.scale(loss).backward()
                losses.append(loss.item() * accum)
                if (k + 1) % accum == 0:
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
            hist["epoch"].append(ep + 1)
            hist["loss"].append(float(np.mean(losses)) if losses else float("nan"))
            last = ep + 1 == ctx.epochs
            if (ep + 1) % C.PROTOCOL["val_every"] == 0 or last:
                v = C.quick_val_miou(predict, ctx.val_ids, "semantic")
                hist["val_epoch"].append(ep + 1)
                hist["val_mIoU"].append(v)
                if ctx.ckpt == "best_val" and v > best[0]:
                    best = (v, {k: t_.detach().cpu().clone() for k, t_ in model.state_dict().items()})
                print(f"   epoch {ep + 1}/{ctx.epochs} loss={hist['loss'][-1]:.4f} val_mIoU={v:.4f} ({time.time() - t:.0f}s/ep)")
        if ctx.ckpt == "best_val" and best[1] is not None:
            model.load_state_dict(best[1])
        model.eval()

        def save(dst):
            dst = Path(str(dst) + ".pth")
            torch.save(model.state_dict(), dst)
            return dst

        return C.Trained(predict, model, save=save, history=hist,
                         extra=dict(init=init_desc, recipe=RECIPE, phys_batch=pb, accum=accum, steps=step))
    return train
