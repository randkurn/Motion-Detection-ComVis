"""Bikin ground truth bbox per frame secara semi-otomatis.

Cara kerjanya sengaja beda dari dua detektor yang diuji:
1. Latar bersih = median temporal dari seluruh frame video (orang selalu
   berpindah, jadi di median dia hilang).
2. Tiap frame dinormalkan kecerahannya ke latar (video lampu & redup).
3. Selisih ke latar -> threshold -> morfologi -> kotak.
4. Hasilnya dicek pakai lembar kontak di results/images/gt_check_*.jpg.
   Rentang frame yang salah ditimpa dengan dataset/annotations/koreksi_manual.csv.

Output: dataset/annotations/<video>.csv  (frame,obj,x,y,w,h) resolusi asli.
"""
import csv
import os
import sys

import cv2
import numpy as np

import config as C
from detect import merge_boxes
from video import read_frames

THR = 38
MIN_AREA = 600
FIX_CSV = os.path.join(C.ANNOT, "koreksi_manual.csv")


def plates(frames):
    """Satu latar per 'kondisi lampu'. Video dengan lampu nyala-mati punya dua
    kelompok kecerahan yang jelas terpisah, jadi masing-masing dapat latar sendiri."""
    bright = np.array([float(np.median(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)[: f.shape[0] // 3]))
                       for f in frames])
    if bright.max() - bright.min() > 40:
        cut = (bright.max() + bright.min()) / 2
        groups = [bright >= cut, bright < cut]
    else:
        groups = [np.ones(len(frames), bool)]
    out = []
    for g in groups:
        idx = np.flatnonzero(g)[::3]
        norm = [normalize(frames[i], None) for i in idx]
        out.append((float(np.median(bright[g])), np.median(np.stack(norm), axis=0).astype(np.uint8)))
    return out, bright


def pick_plate(pl, b):
    return min(pl, key=lambda p: abs(p[0] - b))[1]


def normalize(f, ref_med):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # median baris atas (dinding) dipakai sebagai patokan kecerahan
    med = float(np.median(g[: g.shape[0] // 3])) + 1e-3
    target = 128.0 if ref_med is None else ref_med
    return np.clip(g * (target / med), 0, 255).astype(np.uint8)


def load_fixes():
    """koreksi_manual.csv: video,f0,f1,aksi[,x,y,w,h]
    aksi = 'kosong'  -> tidak ada objek di rentang itu
           'kotak'   -> pakai kotak tetap (resolusi asli) untuk objek tunggal
           'buang_kecil' -> hapus kotak dengan tinggi < w (param w dipakai sbg batas tinggi)
           'buang_zona'  -> hapus kotak yang titik tengahnya ada di area x,y,w,h
    """
    fixes = {}
    if not os.path.exists(FIX_CSV):
        return fixes
    with open(FIX_CSV, newline="") as fh:
        for r in csv.DictReader(fh):
            if not r["video"] or r["video"].startswith("#"):
                continue
            fixes.setdefault(r["video"], []).append(r)
    return fixes


def annotate(name, fixes):
    frames = read_frames(C.raw_path(name), (C.WORK_W, C.WORK_H))
    pl, bright = plates(frames)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 25))
    rows = []
    for i, f in enumerate(frames):
        g = cv2.GaussianBlur(normalize(f, 128.0), (5, 5), 0)
        d = cv2.absdiff(g, cv2.GaussianBlur(pick_plate(pl, bright[i]), (5, 5), 0))
        m = cv2.threshold(d, THR, 255, cv2.THRESH_BINARY)[1]
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = merge_boxes([cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) > MIN_AREA], gap=4)
        boxes = [tuple(int(v * C.SCALE) for v in b) for b in boxes]
        boxes = apply_fixes(name, i, boxes, fixes)
        for j, b in enumerate(sorted(boxes)):
            rows.append((i, j, *b))
    path = os.path.join(C.ANNOT, name + ".csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "obj", "x", "y", "w", "h"])
        w.writerows(rows)
    check_sheet(name, frames, rows)
    return len(frames), len(rows)


def apply_fixes(name, i, boxes, fixes):
    for r in fixes.get(name, []):
        if not int(r["f0"]) <= i <= int(r["f1"]):
            continue
        if r["aksi"] == "kosong":
            boxes = []
        elif r["aksi"] == "kotak":
            boxes = [tuple(int(r[k]) for k in "xywh")]
        elif r["aksi"] == "buang_kecil":
            boxes = [b for b in boxes if b[3] >= int(r["w"])]
        elif r["aksi"] == "buang_zona":
            zx, zy, zw, zh = (int(r[k]) for k in "xywh")
            boxes = [b for b in boxes
                     if not (zx <= b[0] + b[2] / 2 <= zx + zw and zy <= b[1] + b[3] / 2 <= zy + zh)]
    return boxes


def check_sheet(name, frames, rows, n=24):
    by_f = {}
    for fr, _, x, y, w, h in rows:
        by_f.setdefault(fr, []).append((x, y, w, h))
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    tiles = []
    for i in idx:
        t = frames[i].copy()
        for x, y, w, h in by_f.get(i, []):
            s = 1 / C.SCALE
            cv2.rectangle(t, (int(x * s), int(y * s)), (int((x + w) * s), int((y + h) * s)), (0, 0, 255), 2)
        cv2.putText(t, str(i), (6, 18), cv2.FONT_HERSHEY_PLAIN, 1.3, (0, 255, 255), 2)
        tiles.append(t)
    grid = np.vstack([np.hstack(tiles[r:r + 6]) for r in range(0, n, 6)])
    cv2.imwrite(os.path.join(C.OUT, "images", f"gt_check_{name}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 80])


def main(names):
    C.ensure(C.ANNOT, os.path.join(C.OUT, "images"))
    fixes = load_fixes()
    for name in names:
        n, k = annotate(name, fixes)
        print(f"{name}: {n} frame, {k} kotak")


if __name__ == "__main__":
    main(sys.argv[1:] or list(C.VIDEOS))
