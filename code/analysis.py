"""Analisis hasil benchmark: tabel rata-rata, efisiensi, lintas dataset, uji statistik, grafik."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

import jambuin_common as C

MODEL_ORDER = list(C.FAMILY)
LABEL = {
    "yolov8n": "YOLOv8n-seg", "yolov8s": "YOLOv8s-seg", "yolo11n": "YOLO11n-seg", "yolo11s": "YOLO11s-seg",
    "yolo26n": "YOLO26n-seg", "yolo26s": "YOLO26s-seg", "maskrcnn_r50": "Mask R-CNN R50-FPN",
    "deeplabv3p_mnv2": "DeepLabV3+ MobileNetV2", "unet_r34": "U-Net ResNet34", "segformer_b0": "SegFormer MiT-B0",
    "segnext_t": "SegNeXt MSCAN-T", "mask2former_swint": "Mask2Former Swin-T",
}
MAIN = ["mIoU", "mIoU_fg", "mDice", "IoU_latar", "IoU_sehat", "IoU_tidak_sehat", "Dice_sehat", "Dice_tidak_sehat",
        "Prec_tidak_sehat", "Rec_tidak_sehat", "mAP50", "mAP50_95"]


def _ord(df):
    df = df.copy()
    df["model"] = pd.Categorical(df["model"], [m for m in MODEL_ORDER if m in set(df["model"])], ordered=True)
    return df.sort_values(["model"])


def in_domain(df):
    return df[df.train_ds == df.test_ds]


def mean_std_table(df, metrics=MAIN, digits=4):
    d = _ord(in_domain(df))
    g = d.groupby(["train_ds", "model"], observed=True)
    rows = []
    for (ds, mk), x in g:
        r = dict(dataset=ds, family=C.FAMILY[mk], model=LABEL[mk], runs=len(x))
        for m in metrics:
            if m in x and x[m].notna().any():
                r[m] = f"{x[m].mean():.{digits}f} ± {x[m].std(ddof=1) if len(x) > 1 else 0:.{digits}f}"
        rows.append(r)
    return pd.DataFrame(rows)


def numeric_table(df, metrics=MAIN):
    d = _ord(in_domain(df))
    agg = d.groupby(["train_ds", "model"], observed=True)[[m for m in metrics if m in d]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["runs"] = d.groupby(["train_ds", "model"], observed=True).size()
    return agg.reset_index()


def efficiency_table(df):
    d = _ord(in_domain(df))
    d = d.assign(gpu=d.gpu.fillna("-"))
    cols = [c for c in ["params_M", "GFLOPs", "latency_fwd_ms", "latency_e2e_ms", "train_time_s"] if c in d]
    t = d.groupby(["model", "gpu"], observed=True)[cols].median().reset_index()
    t["model"] = t["model"].map(LABEL)
    if "train_time_s" in t:
        t["train_time_min"] = t.pop("train_time_s") / 60
    return t


def cross_dataset(df, metric="mIoU"):
    d = _ord(df)
    t = d.pivot_table(index=["model", "train_ds"], columns="test_ds", values=metric, aggfunc="mean", observed=True)
    return t[[c for c in C.DATASETS if c in t.columns]]


def dataset_effect(df, metric="mIoU"):
    """Apakah menambah data dari sumber lain membantu? Bandingkan train sendiri vs train gabungan,
    diuji pada fold uji yang SAMA (pasangan seed x fold)."""
    rows = []
    for mk in [m for m in MODEL_ORDER if m in set(df.model)]:
        for tgt in ["primer", "sekunder"]:
            a = df[(df.model == mk) & (df.train_ds == tgt) & (df.test_ds == tgt)].set_index(["seed", "fold"])[metric]
            b = df[(df.model == mk) & (df.train_ds == "gabungan") & (df.test_ds == tgt)].set_index(["seed", "fold"])[metric]
            other = "sekunder" if tgt == "primer" else "primer"
            c = df[(df.model == mk) & (df.train_ds == other) & (df.test_ds == tgt)].set_index(["seed", "fold"])[metric]
            j = a.index.intersection(b.index)
            r = dict(model=LABEL[mk], test=tgt, n_pair=len(j),
                     **{f"train_{tgt}": a.mean(), "train_gabungan": b.mean(), f"train_{other}(lintas)": c.mean()})
            if len(j) >= 5:
                diff = (b[j] - a[j]).values
                r["selisih_gabungan_minus_sendiri"] = diff.mean()
                r["gabungan_menang"] = f"{(diff > 0).sum()}/{len(diff)}"
                r["p_wilcoxon"] = _wilcoxon(diff)
            rows.append(r)
    return pd.DataFrame(rows)


def _wilcoxon(diff):
    from scipy.stats import wilcoxon
    diff = np.asarray(diff)
    if np.allclose(diff, 0):
        return 1.0
    try:
        return float(wilcoxon(diff).pvalue)
    except ValueError:
        return float("nan")


def corrected_ttest(diff, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test untuk repeated k-fold:
    var dikoreksi dengan (1/J + n_test/n_train) karena data latih antarfold tumpang tindih."""
    from scipy.stats import t as tdist
    diff = np.asarray(diff, dtype=float)
    J = len(diff)
    if J < 2:
        return float("nan"), float("nan")
    var = diff.var(ddof=1)
    if var == 0:
        return float("inf") if diff.mean() != 0 else 0.0, 0.0 if diff.mean() != 0 else 1.0
    tstat = diff.mean() / math.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * tdist.sf(abs(tstat), J - 1)
    return float(tstat), float(p)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def stat_tests(df, train_ds, metric="mIoU", reference=None):
    """Friedman lintas model (blok = pasangan seed x fold yang lengkap) + uji berpasangan terhadap
    model referensi (default: rata-rata tertinggi) dengan Wilcoxon (Holm) dan corrected t-test."""
    from scipy.stats import friedmanchisquare
    d = in_domain(df)
    d = d[d.train_ds == train_ds]
    wide = d.pivot_table(index=["seed", "fold"], columns="model", values=metric, observed=True)
    wide = wide[[m for m in MODEL_ORDER if m in wide.columns]].dropna()
    if wide.shape[1] < 2 or len(wide) < 2:
        return None, pd.DataFrame()
    fr = friedmanchisquare(*[wide[c].values for c in wide.columns]) if wide.shape[1] >= 3 else None
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    ref = reference or wide.mean().idxmax()
    # rasio n_test/n_train untuk koreksi Nadeau-Bengio; fallback = proporsi split (uji ~20%, latih ~70%)
    if "n_train" in d and d.n_train.notna().any() and "n_images" in d and d.n_images.notna().any():
        n_tr, n_te = d.n_train.median(), d.n_images.median()
    else:
        n_tr, n_te = 0.7, 0.2
    rows = []
    for mk in wide.columns:
        if mk == ref:
            continue
        diff = (wide[ref] - wide[mk]).values
        tstat, p_c = corrected_ttest(diff, n_tr, n_te)
        rows.append(dict(pembanding=LABEL[mk], referensi=LABEL[ref], n_split=len(diff), selisih_rata2=diff.mean(),
                         ref_menang=f"{(diff > 0).sum()}/{len(diff)}", p_wilcoxon=_wilcoxon(diff),
                         p_corrected_t=p_c))
    t = pd.DataFrame(rows)
    if len(t):
        t["p_wilcoxon_holm"] = holm(t.p_wilcoxon.fillna(1).values)
        t["p_corrected_t_holm"] = holm(t.p_corrected_t.fillna(1).values)
    info = dict(dataset=train_ds, metric=metric, n_blok=len(wide), models=list(wide.columns),
                friedman_chi2=None if fr is None else float(fr.statistic),
                friedman_p=None if fr is None else float(fr.pvalue),
                rata2_peringkat={LABEL[k]: round(v, 2) for k, v in ranks.items()})
    return info, t


def selection_rule(df, train_ds="gabungan", metric="mIoU", tol=0.01, latency_col="latency_fwd_ms"):
    """Aturan pemilihan model (ditulis sebelum melihat hasil): kandidat = model dengan rata-rata metrik
    tidak lebih dari `tol` di bawah model terbaik; pilih yang latency-nya paling rendah."""
    d = in_domain(df)
    d = d[d.train_ds == train_ds]
    g = d.groupby("model", observed=True).agg(score=(metric, "mean"), lat=(latency_col, "median"),
                                              params=("params_M", "median")).dropna()
    best = g.score.max()
    cand = g[g.score >= best - tol].sort_values("lat")
    g["kandidat"] = g.index.isin(cand.index)
    g.index = g.index.map(LABEL)
    return g.sort_values("score", ascending=False), (LABEL[cand.index[0]] if len(cand) else None)


def plot_box(df, metric="mIoU", ax=None):
    import matplotlib.pyplot as plt
    d = _ord(in_domain(df))
    dss = [x for x in C.DATASETS if x in set(d.train_ds)]
    fig, axes = plt.subplots(1, len(dss), figsize=(6 * len(dss), 5), sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], dss):
        x = d[d.train_ds == ds]
        models = [m for m in MODEL_ORDER if m in set(x.model)]
        ax.boxplot([x[x.model == m][metric].dropna() for m in models], showmeans=True)
        ax.set_xticks(range(1, len(models) + 1), [LABEL[m] for m in models], rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{metric} | latih & uji: {ds}")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_pareto(df, train_ds="gabungan", metric="mIoU", latency_col="latency_fwd_ms"):
    import matplotlib.pyplot as plt
    d = in_domain(df)
    d = d[d.train_ds == train_ds]
    g = d.groupby("model", observed=True).agg(m=(metric, "mean"), s=(metric, "std"), lat=(latency_col, "median"),
                                              fam=("family", "first"))
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for fam, mk in zip(["YOLO", "CNN", "Transformer"], ["o", "s", "^"]):
        x = g[g.fam == fam]
        ax.errorbar(x.lat, x.m, yerr=x.s, fmt=mk, capsize=3, label=fam)
        for k, r in x.iterrows():
            ax.annotate(LABEL[k], (r.lat, r.m), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel(f"{latency_col} (ms, median, batch 1)")
    ax.set_ylabel(f"{metric} (rata-rata ± sd)")
    ax.set_title(f"Akurasi vs kecepatan | {train_ds}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ grafik tambahan
# Palet kategorikal tervalidasi (urutan tetap, buta-warna aman pada pasangan bersebelahan).
# Kontras sebagian warna < 3:1 terhadap putih -> setiap garis diberi label langsung + penanda berbeda.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
FAMILIES = ["YOLO", "CNN", "Transformer"]
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#b3b3b3")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _family_models(models):
    """{family: [model_key, ...]} dalam urutan MODEL_ORDER; warna = posisi dalam family (tetap)."""
    return {f: [m for m in MODEL_ORDER if m in set(models) and C.FAMILY[m] == f] for f in FAMILIES}


def _color(mk):
    same = [m for m in MODEL_ORDER if C.FAMILY[m] == C.FAMILY[mk]]
    i = same.index(mk)
    return SERIES[i % len(SERIES)], MARKERS[i % len(MARKERS)]


def load_histories(seeds=(10,), smoke=False):
    """Riwayat training dari JSON hasil -> DataFrame panjang: model, train_ds, seed, fold, epoch, kind, value.
    kind: 'loss_rel' (loss latih / loss epoch 1), 'val_mIoU' (non-YOLO), 'val_mask_mAP50_95' (YOLO, Ultralytics).
    Catatan: 'val' di sini = fold uji itu sendiri, jadi kurva hanya deskriptif (tidak dipakai memilih epoch)."""
    import json
    rows = []
    for p in sorted(C.results_dir(smoke).glob("*/*/*.json")):
        r = json.load(open(p))
        if seeds and r.get("seed") not in seeds:
            continue
        h = r.get("history") or {}
        key = dict(model=r["model"], train_ds=r["train_ds"], seed=r["seed"], fold=r["fold"])
        if "loss" in h:  # model non-YOLO
            ep, loss = h.get("epoch", []), h["loss"]
            for e, v in zip(ep, loss):
                rows.append(dict(key, epoch=e, kind="loss_rel", value=v / loss[0] if loss and loss[0] else np.nan))
            for e, v in zip(h.get("val_epoch", []), h.get("val_mIoU", [])):
                rows.append(dict(key, epoch=e, kind="val_mIoU", value=v))
        elif "epoch" in h:  # YOLO (results.csv Ultralytics)
            ep = h["epoch"]
            tl = [k for k in h if k.startswith("train/") and k.endswith("loss")]
            if tl:
                tot = np.sum([np.asarray(h[k], float) for k in tl], axis=0)
                for e, v in zip(ep, tot):
                    rows.append(dict(key, epoch=e, kind="loss_rel", value=v / tot[0] if tot[0] else np.nan))
            mk = next((k for k in h if "mAP50-95(M)" in k), None)
            if mk:
                for e, v in zip(ep, h[mk]):
                    rows.append(dict(key, epoch=e, kind="val_mask_mAP50_95", value=v))
    return pd.DataFrame(rows)


def plot_curves(hist, train_ds="gabungan"):
    """Kurva training per family (kolom): baris atas loss latih relatif, baris bawah metrik validasi.
    Garis = rata-rata antar fold, pita = ± sd."""
    import matplotlib.pyplot as plt
    h = hist[hist.train_ds == train_ds]
    fam = _family_models(h.model.unique())
    cols = [f for f in FAMILIES if fam[f]]
    fig, axes = plt.subplots(2, len(cols), figsize=(5.2 * len(cols), 7.5), squeeze=False)
    for j, f in enumerate(cols):
        for i, kinds in enumerate([("loss_rel",), ("val_mask_mAP50_95", "val_mIoU")]):
            ax = axes[i][j]
            _style(ax)
            ylab = None
            for mk in fam[f]:
                x = h[(h.model == mk) & h.kind.isin(kinds)]
                if x.empty:
                    continue
                ylab = x.kind.iloc[0]
                g = x.groupby("epoch").value.agg(["mean", "std"]).reset_index()
                c, m = _color(mk)
                every = max(1, len(g) // 8)
                ax.plot(g.epoch, g["mean"], color=c, lw=2, marker=m, ms=5, markevery=every, label=LABEL[mk])
                ax.fill_between(g.epoch, g["mean"] - g["std"].fillna(0), g["mean"] + g["std"].fillna(0),
                                color=c, alpha=0.15, lw=0)
            names = dict(loss_rel="Loss latih (relatif thd epoch 1)", val_mIoU="mIoU validasi",
                         val_mask_mAP50_95="mAP50-95 mask validasi")
            ax.set_ylabel(names.get(ylab, ""), color=INK, fontsize=9)
            ax.set_xlabel("Epoch", color=INK, fontsize=9)
            if i == 0:
                ax.set_title(f, color=INK, fontsize=11, loc="left")
                ax.set_yscale("log")
            if ax.lines:
                ax.legend(fontsize=7, frameon=False, labelcolor=INK)
    fig.suptitle(f"Kurva training (seed {', '.join(map(str, sorted(h.seed.unique())))}, rata-rata ± sd {h.fold.nunique()}"
                 f" fold) | latih: {train_ds}", color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Validasi = fold uji; kurva hanya deskriptif. Bobot yang dievaluasi = epoch terakhir.",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    return fig


def plot_per_class(df, train_ds="gabungan", metric="IoU"):
    """IoU per kelas (latar, sehat, tidak sehat) per model, rata-rata ± sd, in-domain."""
    import matplotlib.pyplot as plt
    d = in_domain(df)
    d = d[d.train_ds == train_ds]
    cls = [f"{metric}_latar", f"{metric}_sehat", f"{metric}_tidak_sehat"]
    names = ["Latar", "Sehat", "Tidak sehat"]
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    g = d.groupby("model", observed=True)[cls].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(models) + 2), 5))
    _style(ax)
    w = 0.26
    xs = np.arange(len(models))
    for k, (c, n) in enumerate(zip(cls, names)):
        mean = [g.loc[m, (c, "mean")] for m in models]
        sd = [g.loc[m, (c, "std")] for m in models]
        ax.bar(xs + (k - 1) * w, mean, width=w - 0.03, color=SERIES[k], label=n,
               yerr=sd, error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    ax.set_xticks(xs, [LABEL[m] for m in models], rotation=35, ha="right", fontsize=8, color=INK)
    lo = np.nanmin(g.xs("mean", axis=1, level=1).values)
    ax.set_ylim(max(0, lo - 0.1), 1.02)
    ax.set_ylabel(f"{metric} (rata-rata ± sd)", color=INK, fontsize=9)
    ax.set_title(f"{metric} per kelas | latih & uji: {train_ds}", color=INK, fontsize=11, loc="left", pad=22)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.0), labelcolor=INK)
    fig.tight_layout()
    return fig


def plot_cross_heatmap(df, metric="mIoU"):
    """Heatmap mIoU lintas dataset: baris = model, kolom = latih -> uji. Diagonal (in-domain) ditandai *."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    t = cross_dataset(df, metric)
    models = [m for m in MODEL_ORDER if m in set(t.index.get_level_values(0))]
    combos = [(a, b) for a in C.DATASETS for b in C.DATASETS]
    M = np.array([[t[b].get((m, a), np.nan) if b in t else np.nan for a, b in combos] for m in models], float)
    cmap = LinearSegmentedColormap.from_list("biru", BLUES)
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(models) + 2))
    vmin = np.nanmin(M)
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=1.0, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            dark = (v - vmin) / (1.0 - vmin + 1e-9) > 0.55
            star = "*" if combos[j][0] == combos[j][1] else ""
            ax.text(j, i, f"{v:.3f}{star}", ha="center", va="center", fontsize=7.5,
                    color="white" if dark else INK)
    ax.set_xticks(range(len(combos)), [f"{a}\n-> {b}" for a, b in combos], fontsize=8, color=INK)
    ax.set_yticks(range(len(models)), [LABEL[m] for m in models], fontsize=8, color=INK)
    for x in (2.5, 5.5):
        ax.axvline(x, color="white", lw=3)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"{metric} lintas dataset (latih -> uji); * = in-domain", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    return fig


def apply_latency(df, prof):
    """Ganti kolom efisiensi di df dengan hasil profil ulang di satu GPU (notebook 11), agar adil."""
    cols = [c for c in ["params_M", "GFLOPs", "latency_fwd_ms", "latency_fwd_ms_p90", "latency_e2e_ms", "gpu"]
            if c in prof]
    p = prof.set_index("model")[cols]
    d = df.copy()
    for c in cols:
        m = d.model.map(p[c])
        d[c] = m.where(m.notna(), np.nan if c != "gpu" else None)
    return d


def export_excel(df, path):
    with pd.ExcelWriter(path) as xw:
        mean_std_table(df).to_excel(xw, sheet_name="ringkasan_mean_sd", index=False)
        numeric_table(df).to_excel(xw, sheet_name="ringkasan_angka", index=False)
        efficiency_table(df).to_excel(xw, sheet_name="efisiensi", index=False)
        cross_dataset(df).to_excel(xw, sheet_name="lintas_dataset_mIoU")
        dataset_effect(df).to_excel(xw, sheet_name="efek_dataset", index=False)
        for ds in C.DATASETS:
            info, t = stat_tests(df, ds)
            if info:
                t.to_excel(xw, sheet_name=f"uji_{ds}", index=False)
        df.to_excel(xw, sheet_name="semua_run", index=False)
    return path
