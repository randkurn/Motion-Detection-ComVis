"""Grafik untuk laporan. Jalankan setelah main.py dan experiments.py.

    python src/plots.py
"""
import csv
import os
from collections import defaultdict

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config as C  # noqa: E402
import evaluate as E  # noqa: E402
from video import fps_of  # noqa: E402

P = os.path.join(C.OUT, "plots")
CFG_COLORS = {"FrameDiff+Centroid": "#9c6b30", "FrameDiff+Kalman": "#d9a441",
              "MOG2+Centroid": "#2f5d62", "MOG2+Kalman": "#5e9c8f"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.6,
    "figure.dpi": 130, "savefig.bbox": "tight",
})


def title(ax, text):
    ax.set_title(text, family="DejaVu Serif", fontsize=11, loc="left")


def load_metrics():
    with open(os.path.join(C.OUT, "metrics.csv"), newline="") as fh:
        return list(csv.DictReader(fh))


def short(v):
    return v.split("_")[0]


def per_video_bars(rows, key, fname, label, ylim=None):
    vids = list(C.VIDEOS)
    cfgs = list(CFG_COLORS)
    val = {(r["video"], f"{r['detector']}+{r['tracker']}"): float(r[key]) for r in rows}
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(len(vids))
    for i, c in enumerate(cfgs):
        ax.bar(x + (i - 1.5) * 0.2, [val.get((v, c), np.nan) for v in vids], 0.2,
               color=CFG_COLORS[c], label=c)
    ax.set_xticks(x, [short(v) for v in vids])
    for b in (3.5, 7.5):
        ax.axvline(b, color="#888", lw=0.8, ls=":")
    ax.set_ylabel(label)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    fig.savefig(os.path.join(P, fname))
    plt.close(fig)


def summary(rows):
    cfgs = list(CFG_COLORS)
    agg = defaultdict(list)
    for r in rows:
        agg[f"{r['detector']}+{r['tracker']}"].append(r)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3))
    for ax, (k, lab) in zip(axes, [("f1", "F1 rata-rata"), ("position_error", "error posisi (px)"),
                                   ("id_switches", "total ID switch"), ("fps", "FPS rata-rata")]):
        vals = []
        for c in cfgs:
            xs = [float(r[k]) for r in agg[c] if r[k] not in ("", "nan")]
            vals.append(sum(xs) if k == "id_switches" else np.mean(xs))
        ax.barh(range(len(cfgs)), vals, color=[CFG_COLORS[c] for c in cfgs])
        ax.set_yticks(range(len(cfgs)), cfgs if ax is axes[0] else [""] * len(cfgs))
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:.2f}" if k in ("f1",) else f" {v:.0f}", va="center", fontsize=8)
        ax.invert_yaxis()
        title(ax, lab)
    fig.savefig(os.path.join(P, "ringkasan_konfigurasi.png"))
    plt.close(fig)


def load_tracks(name, det="MOG2", trk="Kalman"):
    out = defaultdict(list)
    with open(os.path.join(C.OUT, "tracks", f"{name}__{det}__{trk}.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            out[int(r["id"])].append(r)
    return out


def trajectory(name):
    cap = cv2.VideoCapture(C.raw_path(name))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 5)
    ok, bg = cap.read()
    cap.release()
    tr = load_tracks(name)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.imshow(cv2.cvtColor(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB), alpha=0.55)
    cmap = plt.get_cmap("tab10")
    for k, (tid, rs) in enumerate(sorted(tr.items(), key=lambda t: -len(t[1]))):
        if len(rs) < 15:
            continue
        xs = [float(r["cx"]) for r in rs]
        ys = [float(r["cy"]) for r in rs]
        ax.plot(xs, ys, "-", color=cmap(k % 10), lw=1.6, label=f"ID {tid}")
        ax.plot(xs[0], ys[0], "o", color=cmap(k % 10), ms=4)
        ax.plot(xs[-1], ys[-1], "s", color=cmap(k % 10), ms=4)
    ax.set_xlim(0, bg.shape[1])
    ax.set_ylim(bg.shape[0], 0)
    ax.axis("off")
    ax.legend(fontsize=7, frameon=False, loc="upper left", ncol=3)
    title(ax, f"{name}  (MOG2 + Kalman, {n} frame)")
    fig.savefig(os.path.join(P, f"{name}_lintasan.png"))
    plt.close(fig)


def main_track(name, det):
    tr = load_tracks(name, det)
    return max(tr.values(), key=len) if tr else []


def fall_series(name, falls):
    fps = fps_of(C.raw_path(name))
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True)
    for det, ls in (("FrameDiff", "-"), ("MOG2", "--")):
        tr = load_tracks(name, det)
        if not tr:
            continue
        # gabungkan semua track: ambil per frame kotak dengan luas terbesar
        best = {}
        for rs in tr.values():
            for r in rs:
                if r["prediksi"] == "1":
                    continue
                f = int(r["frame"])
                a = float(r["w"]) * float(r["h"])
                if f not in best or a > best[f][0]:
                    best[f] = (a, r)
        fs = sorted(best)
        t = np.array(fs) / fps
        ratio = np.array([float(best[f][1]["rasio_wh"]) for f in fs])
        cy = np.array([float(best[f][1]["cy"]) for f in fs])
        vy = np.zeros_like(cy)
        vy[6:] = (cy[6:] - cy[:-6]) * fps / np.maximum(np.array(fs[6:]) - np.array(fs[:-6]), 1)
        # median 9 frame: buang lonjakan karena kotak terbesar berpindah ke track lain
        pad = np.pad(vy, 4, mode="edge")
        vy = np.median(np.lib.stride_tricks.sliding_window_view(pad, 9), axis=1)
        jatuh = [f / fps for f in fs if best[f][1]["jatuh"] == "1"]
        axes[0].plot(t, ratio, ls, lw=1.1, label=det)
        axes[1].plot(t, vy, ls, lw=1.1, label=det)
        if jatuh:
            axes[0].plot(jatuh[0], 1.0, "v", ms=8, color="crimson")
    axes[0].axhline(C.FALL_RATIO_UP, color="#777", lw=0.8, ls=":")
    axes[0].axhline(C.FALL_RATIO_DOWN, color="crimson", lw=0.8, ls=":")
    axes[1].axhline(C.FALL_VY, color="crimson", lw=0.8, ls=":")
    axes[0].set_ylabel("rasio w/h")
    axes[1].set_ylabel("vy (px/s, + = turun)")
    axes[1].set_xlabel("waktu (s)")
    axes[1].set_ylim(-600, 900)
    axes[0].set_ylim(0, 2.5)
    span = falls.get(name)
    for ax in axes:
        if span:
            ax.axvspan(span[0] / fps, span[1] / fps, color="#f4c7c3", alpha=0.6, lw=0)
            ax.axvspan(span[1] / fps, span[2] / fps, color="#eeeeee", alpha=0.7, lw=0)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    title(axes[0], f"{name}: rasio bbox & kecepatan vertikal"
                   + ("  (merah = proses jatuh, abu = terbaring)" if span else "  (tidak ada jatuh)"))
    fig.savefig(os.path.join(P, f"{name}_jatuh.png"))
    plt.close(fig)


def speed_profile(name="b03_jalan_lari"):
    fps = fps_of(C.raw_path(name))
    rs = main_track(name, "FrameDiff")
    t = np.array([int(r["frame"]) for r in rs]) / fps
    v = np.array([float(r["v_px_s"]) if r["v_px_s"] else np.nan for r in rs])
    k = 9
    vs = np.convolve(np.nan_to_num(v), np.ones(k) / k, mode="same")
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.plot(t, v, color="#cccccc", lw=0.8, label="mentah")
    ax.plot(t, vs, color="#9c6b30", lw=1.6, label=f"rata-rata {k} frame")
    ax.set_xlabel("waktu (s)")
    ax.set_ylabel("kecepatan (px/s)")
    ax.legend(frameon=False, fontsize=8)
    title(ax, f"{name}: kecepatan centroid (FrameDiff + Kalman track terpanjang)")
    fig.savefig(os.path.join(P, f"{name}_kecepatan.png"))
    plt.close(fig)


def sweep_plot():
    path = os.path.join(C.OUT, "sweep_detector.csv")
    if not os.path.exists(path):
        return
    agg = defaultdict(list)
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            agg[(r["detector"], r["param"])].append((float(r["f1"]), float(r["fps"])))
    keys = list(agg)
    f1 = [np.mean([a for a, _ in agg[k]]) for k in keys]
    fig, ax = plt.subplots(figsize=(8, 3))
    cols = ["#9c6b30" if k[0] == "FrameDiff" else "#2f5d62" for k in keys]
    ax.bar(range(len(keys)), f1, color=cols)
    ax.set_xticks(range(len(keys)), [f"{k[0]}\n{k[1]}" for k in keys], fontsize=7)
    for i, v in enumerate(f1):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 rata-rata 12 video")
    title(ax, "Variasi parameter detektor")
    fig.savefig(os.path.join(P, "sweep_detektor.png"))
    plt.close(fig)


def lying_plot(rows):
    vids = [v for v in C.VIDEOS if v.startswith("e")]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    x = np.arange(len(vids))
    for i, d in enumerate(("FrameDiff", "MOG2")):
        vals = [float(next(r["lying_recall"] for r in rows if r["video"] == v and r["detector"] == d))
                for v in vids]
        ax.bar(x + (i - 0.5) * 0.35, vals, 0.35, color=CFG_COLORS[d + "+Kalman"], label=d)
    ax.set_xticks(x, vids, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("recall saat terbaring")
    ax.legend(frameon=False, fontsize=8)
    title(ax, "Apakah orang yang terbaring diam masih terdeteksi?")
    fig.savefig(os.path.join(P, "recall_terbaring.png"))
    plt.close(fig)


def main():
    C.ensure(P)
    rows = load_metrics()
    per_video_bars(rows, "f1", "f1_per_video.png", "F1 deteksi", (0, 1.05))
    per_video_bars(rows, "position_error", "error_posisi_per_video.png", "error posisi (px)")
    per_video_bars(rows, "id_switches", "id_switch_per_video.png", "ID switch")
    summary(rows)
    lying_plot(rows)
    falls = E.load_falls()
    for v in C.VIDEOS:
        trajectory(v)
    for v in ("e01_jatuh_depan", "e02_jatuh_samping", "e03_jatuh_ditolong", "e04_jatuh_redup",
              "b04_diam_berdiri", "m03_occlusion_papan"):
        fall_series(v, falls)
    speed_profile()
    sweep_plot()
    print("grafik ->", P)


if __name__ == "__main__":
    main()
