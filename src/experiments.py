"""Eksperimen tambahan di luar pipeline utama.

    python src/experiments.py sweep   # variasi parameter detektor  -> results/sweep_detector.csv
    python src/experiments.py fall    # variasi aturan deteksi jatuh -> results/fall_rules.csv

`fall` memakai file results/tracks/*.csv, jadi jalankan main.py dulu.
"""
import csv
import os
import sys
import time

import cv2

import config as C
import detect
import evaluate as E
from fall import FallDetector
from video import fps_of, read_frames


def sweep():
    grid = [("FrameDiff", dict(thresh=t)) for t in (12, 22, 35)]
    grid += [("MOG2", dict(history=h, var=v)) for h in (150, 400) for v in (16, 32, 50)]
    cache = {n: read_frames(C.raw_path(n), (C.WORK_W, C.WORK_H)) for n in C.VIDEOS}
    rows = []
    for det_name, params in grid:
        for name, frames in cache.items():
            if det_name == "FrameDiff":
                det = detect.FrameDiff(thresh=params["thresh"])
            else:
                C.MOG2_HISTORY, C.MOG2_VAR = params["history"], params["var"]
                det = detect.MOG2()
            t0 = time.perf_counter()
            boxes = [[tuple(int(v * C.SCALE) for v in b) for b in detect.boxes_from_mask(det.apply(f))]
                     for f in frames]
            dt = time.perf_counter() - t0
            m = E.detection_metrics(E.load_gt(name), boxes, len(frames))
            rows.append(dict(detector=det_name, param=" ".join(f"{k}={v}" for k, v in params.items()),
                             video=name, precision=round(m["precision"], 4), recall=round(m["recall"], 4),
                             f1=round(m["f1"], 4), fps=round(len(frames) / dt, 1)))
        print(det_name, params, "selesai")
    out = os.path.join(C.OUT, "sweep_detector.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("->", out)


_RAW = dict(use_edge=False, min_stand_h=0, confirm_s=0)
RULES = {   # dibangun bertahap: tiap baris menambah satu syarat
    "1 rasio saja":              dict(_RAW, use_vy=False),
    "2 rasio + vy (konsep awal)": dict(_RAW),
    "3 + abaikan tepi frame":    dict(min_stand_h=0, confirm_s=0),
    "4 + tinggi minimal tegak":  dict(confirm_s=0),
    "5 + konfirmasi 0.3 s":      dict(),
    "5 dengan rasio > 0.8":      dict(ratio_down=0.8),
    "5 dengan vy > 250":         dict(vy_min=250),
}


def load_tracks(path):
    by_f = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            b = tuple(int(float(r[k])) for k in ("x", "y", "w", "h"))
            by_f.setdefault(int(r["frame"]), []).append((int(r["id"]), b, r["prediksi"] == "1"))
    return by_f


def fall_rules():
    spans = E.load_falls()
    rows = []
    for det in ("FrameDiff", "MOG2"):
        tracks = {n: load_tracks(os.path.join(C.OUT, "tracks", f"{n}__{det}__Kalman.csv")) for n in C.VIDEOS}
        for rule, kw in RULES.items():
            tp = fp = fn = 0
            delays = []
            fp_videos = []
            for name, by_f in tracks.items():
                fps = fps_of(C.raw_path(name))
                fd = FallDetector(fps, **kw)
                for f in range(max(by_f) + 1 if by_f else 0):
                    fd.update(f, by_f.get(f, []))
                m = E.fall_metrics([f for f, _ in fd.events], spans.get(name), fps)
                tp += m["fall_tp"]
                fp += m["fall_fp"]
                fn += m["fall_fn"]
                if m["fall_fp"]:
                    fp_videos.append(f"{name[:3]}x{m['fall_fp']}")
                if m["fall_tp"]:
                    delays.append(m["fall_delay_s"])
            rows.append(dict(detector=det, aturan=rule, TP=tp, FP=fp, FN=fn,
                             delay_rata2_s=round(sum(delays) / len(delays), 2) if delays else "",
                             video_fp=" ".join(fp_videos)))
    out = os.path.join(C.OUT, "fall_rules.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("->", out)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "fall"
    {"sweep": sweep, "fall": fall_rules}[what]()
