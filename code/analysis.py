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
    n_tr = d.n_train.median() if "n_train" in d else 0.8
    n_te = d.n_images.median() if "n_images" in d else 0.2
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
