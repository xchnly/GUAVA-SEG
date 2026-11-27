"""SegNeXt (MSCAN-T + LightHamHead) dalam PyTorch murni.

Ditulis ulang mengikuti mmsegmentation (mmseg/models/backbones/mscan.py dan
decode_heads/ham_head.py) agar tidak perlu memasang mmcv/mmseg di Colab.
Nama parameter backbone sama persis dengan mmseg sehingga bobot ImageNet
resmi MSCAN-T bisa dimuat langsung.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MSCAN_T_URL = "https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segnext/mscan_t_20230227-119e8c9f.pth"


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.p == 0.0 or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class Mlp(nn.Module):
    def __init__(self, c, hidden, drop=0.0):
        super().__init__()
        self.fc1 = nn.Conv2d(c, hidden, 1)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, 1, 1, bias=True, groups=hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, c, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.dwconv(self.fc1(x))))))


class StemConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(cin, cout // 2, 3, 2, 1), nn.BatchNorm2d(cout // 2), nn.GELU(),
            nn.Conv2d(cout // 2, cout, 3, 2, 1), nn.BatchNorm2d(cout))

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        return x.flatten(2).transpose(1, 2), H, W


class MSCAAttention(nn.Module):
    def __init__(self, c, kernel_sizes=(5, (1, 7), (1, 11), (1, 21)), paddings=(2, (0, 3), (0, 5), (0, 10))):
        super().__init__()
        self.conv0 = nn.Conv2d(c, c, kernel_sizes[0], padding=paddings[0], groups=c)
        for i, (k, p) in enumerate(zip(kernel_sizes[1:], paddings[1:])):
            setattr(self, f"conv{i}_1", nn.Conv2d(c, c, tuple(k), padding=tuple(p), groups=c))
            setattr(self, f"conv{i}_2", nn.Conv2d(c, c, tuple(k[::-1]), padding=tuple(p[::-1]), groups=c))
        self.conv3 = nn.Conv2d(c, c, 1)

    def forward(self, x):
        u = x.clone()
        attn = self.conv0(x)
        a0 = self.conv0_2(self.conv0_1(attn))
        a1 = self.conv1_2(self.conv1_1(attn))
        a2 = self.conv2_2(self.conv2_1(attn))
        attn = self.conv3(attn + a0 + a1 + a2)
        return attn * u


class MSCASpatialAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj_1 = nn.Conv2d(c, c, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = MSCAAttention(c)
        self.proj_2 = nn.Conv2d(c, c, 1)

    def forward(self, x):
        s = x.clone()
        return self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x)))) + s


class MSCABlock(nn.Module):
    def __init__(self, c, mlp_ratio=4.0, drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(c)
        self.attn = MSCASpatialAttention(c)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.BatchNorm2d(c)
        self.mlp = Mlp(c, int(c * mlp_ratio), drop)
        self.layer_scale_1 = nn.Parameter(1e-2 * torch.ones(c))
        self.layer_scale_2 = nn.Parameter(1e-2 * torch.ones(c))

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, H, W)
        x = x + self.drop_path(self.layer_scale_1[:, None, None] * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x)))
        return x.reshape(B, C, N).permute(0, 2, 1)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, patch_size, stride, cin, cout):
        super().__init__()
        self.proj = nn.Conv2d(cin, cout, patch_size, stride, patch_size // 2)
        self.norm = nn.BatchNorm2d(cout)

    def forward(self, x):
        x = self.norm(self.proj(x))
        _, _, H, W = x.shape
        return x.flatten(2).transpose(1, 2), H, W


class MSCAN(nn.Module):
    def __init__(self, embed_dims=(32, 64, 160, 256), mlp_ratios=(8, 8, 4, 4), depths=(3, 3, 5, 2),
                 drop_rate=0.0, drop_path_rate=0.1):
        super().__init__()
        self.num_stages = len(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(self.num_stages):
            pe = StemConv(3, embed_dims[0]) if i == 0 else OverlapPatchEmbed(3, 2, embed_dims[i - 1], embed_dims[i])
            blk = nn.ModuleList([MSCABlock(embed_dims[i], mlp_ratios[i], drop_rate, dpr[cur + j]) for j in range(depths[i])])
            cur += depths[i]
            setattr(self, f"patch_embed{i + 1}", pe)
            setattr(self, f"block{i + 1}", blk)
            setattr(self, f"norm{i + 1}", nn.LayerNorm(embed_dims[i]))

    def forward(self, x):
        B = x.shape[0]
        outs = []
        for i in range(self.num_stages):
            x, H, W = getattr(self, f"patch_embed{i + 1}")(x)
            for b in getattr(self, f"block{i + 1}"):
                x = b(x, H, W)
            x = getattr(self, f"norm{i + 1}")(x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


class ConvGNAct(nn.Sequential):
    def __init__(self, cin, cout, act=True, groups=32):
        layers = [nn.Conv2d(cin, cout, 1, bias=False), nn.GroupNorm(groups, cout)]
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class NMF2D(nn.Module):
    def __init__(self, S=1, R=16, train_steps=6, eval_steps=7, inv_t=1):
        super().__init__()
        self.S, self.R, self.train_steps, self.eval_steps, self.inv_t = S, R, train_steps, eval_steps, inv_t

    @torch.no_grad()
    def _step(self, x, bases, coef):
        num = torch.bmm(x.transpose(1, 2), bases)
        den = coef.bmm(bases.transpose(1, 2).bmm(bases))
        coef = coef * num / (den + 1e-6)
        num = torch.bmm(x, coef)
        den = bases.bmm(coef.transpose(1, 2).bmm(coef))
        bases = bases * num / (den + 1e-6)
        return bases, coef

    def forward(self, x):
        B, C, H, W = x.shape
        dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            D, N = C // self.S, H * W
            x = x.view(B * self.S, D, N)
            bases = F.normalize(torch.rand((B * self.S, D, self.R), device=x.device), dim=1)
            coef = F.softmax(self.inv_t * torch.bmm(x.transpose(1, 2), bases), dim=-1)
            for _ in range(self.train_steps if self.training else self.eval_steps):
                bases, coef = self._step(x, bases, coef)
            num = torch.bmm(x.transpose(1, 2), bases)
            den = coef.bmm(bases.transpose(1, 2).bmm(bases))
            coef = coef * num / (den + 1e-6)
            x = torch.bmm(bases, coef.transpose(1, 2)).view(B, C, H, W)
        return x.to(dtype)


class Hamburger(nn.Module):
    def __init__(self, c=256, R=16):
        super().__init__()
        self.ham_in = nn.Conv2d(c, c, 1)
        self.ham = NMF2D(R=R)
        self.ham_out = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.GroupNorm(32, c))

    def forward(self, x):
        e = F.relu(self.ham_in(x), inplace=True)
        e = self.ham_out(self.ham(e))
        return F.relu(x + e, inplace=True)


class LightHamHead(nn.Module):
    def __init__(self, in_channels=(64, 160, 256), in_index=(1, 2, 3), channels=256, ham_channels=256,
                 num_classes=3, dropout=0.1, R=16):
        super().__init__()
        self.in_index = in_index
        self.squeeze = ConvGNAct(sum(in_channels), ham_channels)
        self.hamburger = Hamburger(ham_channels, R)
        self.align = ConvGNAct(ham_channels, channels)
        self.dropout = nn.Dropout2d(dropout)
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)

    def forward(self, feats):
        xs = [feats[i] for i in self.in_index]
        xs = [F.interpolate(x, size=xs[0].shape[2:], mode="bilinear", align_corners=False) for x in xs]
        x = self.align(self.hamburger(self.squeeze(torch.cat(xs, 1))))
        return self.conv_seg(self.dropout(x))


class SegNeXtT(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.backbone = MSCAN()
        self.decode_head = LightHamHead(num_classes=num_classes)

    def forward(self, x):
        out = self.decode_head(self.backbone(x))
        return F.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)


def load_mscan_t_pretrained(model, path_or_url=MSCAN_T_URL, min_ratio=0.95):
    if str(path_or_url).startswith("http"):
        sd = torch.hub.load_state_dict_from_url(path_or_url, map_location="cpu", progress=True)
    else:
        sd = torch.load(path_or_url, map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {k.replace("backbone.", "", 1) if k.startswith("backbone.") else k: v for k, v in sd.items()}
    own = model.backbone.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    model.backbone.load_state_dict(ok, strict=False)
    n_own = len([k for k in own if not k.endswith("num_batches_tracked")])
    n_ok = len([k for k in ok if not k.endswith("num_batches_tracked")])
    ratio = n_ok / n_own
    print(f"MSCAN-T pretrained: {n_ok}/{n_own} tensor backbone dimuat ({ratio:.1%})")
    if ratio < min_ratio:
        raise RuntimeError("Bobot pretrained MSCAN-T tidak cocok. Periksa file/URL bobot.")
    return model
