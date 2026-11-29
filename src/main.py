"""Pipeline utama.

    python src/main.py                    # semua video
    python src/main.py e01_jatuh_depan    # satu video saja
    python src/main.py --no-video         # metrik saja, tanpa render video

Untuk tiap video: 2 detektor x 2 tracker, semuanya dievaluasi.
Video hasil dirender untuk konfigurasi MOG2 + Kalman (sistem utama kami).
"""
import csv
import math
import os
import sys
import time

import cv2
import numpy as np

import config as C
import evaluate as E
from detect import DETECTORS, boxes_from_mask
from fall import FallDetector
from track import TRACKERS, Tracker
from video import Writer, fps_of, read_frames

MAIN_CFG = ("MOG2", "Kalman")
FIELDS = ["video", "kategori", "aspek", "detector", "tracker", "frames",
          "TP", "FP", "FN", "precision", "recall", "f1", "mean_iou",
          "position_error", "track_coverage", "id_switches", "n_track_ids", "speed_error",
          "lying_recall", "fall_events", "fall_tp", "fall_fp", "fall_fn", "fall_delay_s",
          "det_ms", "trk_ms", "fps"]


def up(b):
    return tuple(int(round(v * C.SCALE)) for v in b)


def run_detector(name, frames):
    det = DETECTORS[name]()
    boxes, masks = [], []
    t0 = time.perf_counter()
    for f in frames:
        m = det.apply(f)
        boxes.append([up(b) for b in boxes_from_mask(m)])
        masks.append(m)
    return boxes, masks, time.perf_counter() - t0


def run_tracker(kind, det_boxes, fps):
    trk = Tracker(kind)
    fall = FallDetector(fps)
    per_frame, fallen = {}, {}
    t0 = time.perf_counter()
    for i, boxes in enumerate(det_boxes):
        # tracker bekerja di resolusi kerja agar MAX_JUMP konsisten
        small = [tuple(int(v / C.SCALE) for v in b) for b in boxes]
        out = [(tid, up(b), pred) for tid, b, pred in trk.step(small, i)]
        per_frame[i] = out
        fallen[i] = fall.update(i, out)
    return per_frame, fallen, [f for f, _ in fall.events], time.perf_counter() - t0


def save_tracks(path, per_frame, fallen, fps):
    hist = {}
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t", "id", "x", "y", "w", "h", "cx", "cy", "v_px_s", "vy_px_s",
                    "rasio_wh", "prediksi", "jatuh"])
        for f in sorted(per_frame):
            for tid, (x, y, bw, bh), pred in per_frame[f]:
                cx, cy = x + bw / 2, y + bh / 2
                v = vy = ""
                prev = hist.get(tid)
                if prev and f - prev[0] > 0:
                    dt = (f - prev[0]) / fps
                    v = round(math.hypot(cx - prev[1], cy - prev[2]) / dt, 1)
                    vy = round((cy - prev[2]) / dt, 1)
                hist[tid] = (f, cx, cy)
                w.writerow([f, round(f / fps, 3), tid, x, y, bw, bh, cx, cy, v, vy,
                            round(bw / bh, 3) if bh else "", int(pred), int(tid in fallen[f])])


# ---------- render ----------
PALETTE = [(60, 76, 231), (113, 204, 46), (219, 152, 52), (15, 196, 241), (182, 89, 155),
           (34, 126, 230), (160, 160, 160)]


def color(tid):
    return PALETTE[tid % len(PALETTE)]


def render(name, frames_full, per_frame, fallen, masks_fd, masks_mog, fps, path):
    H, W = frames_full[0].shape[:2]
    vw = Writer(path, fps, (W, H))
    trail = {}
    font_lbl, font_num, font_big = cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN, cv2.FONT_HERSHEY_TRIPLEX
    for i, fr in enumerate(frames_full):
        img = fr.copy()
        for tid, (x, y, w, h), pred in per_frame.get(i, []):
            c = color(tid)
            trail.setdefault(tid, []).append((int(x + w / 2), int(y + h / 2)))
            pts = trail[tid][-90:]
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, c, 2, cv2.LINE_AA)
            if tid in fallen.get(i, ()):
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
            elif pred:
                for k in range(x, x + w, 12):   # garis putus-putus = posisi prediksi
                    cv2.line(img, (k, y), (min(k + 6, x + w), y), c, 2)
                    cv2.line(img, (k, y + h), (min(k + 6, x + w), y + h), c, 2)
            else:
                cv2.rectangle(img, (x, y), (x + w, y + h), c, 2)
            cv2.putText(img, f"#{tid}", (x + 3, max(14, y - 6)), font_lbl, 0.55, c, 1, cv2.LINE_AA)
            cv2.putText(img, f"w/h {w / max(h, 1):.2f}", (x + 3, y + h - 6), font_num, 1.0,
                        (255, 255, 255), 1, cv2.LINE_AA)
        if fallen.get(i):
            cv2.rectangle(img, (0, H - 46), (W, H), (0, 0, 170), -1)
            cv2.putText(img, "JATUH TERDETEKSI", (16, H - 14), font_big, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        # dua mask kecil di pojok kanan atas
        tw, th = W // 6, H // 6
        for k, (m, lab) in enumerate(((masks_fd[i], "FD"), (masks_mog[i], "MOG2"))):
            t = cv2.cvtColor(cv2.resize(m, (tw, th)), cv2.COLOR_GRAY2BGR)
            x0 = W - (k + 1) * (tw + 6)
            img[6:6 + th, x0:x0 + tw] = t
            cv2.rectangle(img, (x0, 6), (x0 + tw, 6 + th), (255, 255, 255), 1)
            cv2.putText(img, lab, (x0 + 4, 20), font_num, 1.0, (0, 255, 255), 1)
        cv2.putText(img, f"{name}  t={i / fps:5.2f}s", (10, 22), font_num, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(img)
    vw.close()


def mask_sheet(name, frames, masks_fd, masks_mog, path):
    idx = np.linspace(len(frames) * 0.2, len(frames) * 0.8, 4).astype(int)
    rows = []
    for i in idx:
        a = frames[i]
        b = cv2.cvtColor(masks_fd[i], cv2.COLOR_GRAY2BGR)
        c = cv2.cvtColor(masks_mog[i], cv2.COLOR_GRAY2BGR)
        rows.append(np.hstack([a, b, c]))
    cv2.imwrite(path, np.vstack(rows))


def process(name, render_video=True):
    path = C.raw_path(name)
    fps = fps_of(path)
    full = read_frames(path)
    small = [cv2.resize(f, (C.WORK_W, C.WORK_H), interpolation=cv2.INTER_AREA) for f in full]
    n = len(full)
    gt = E.load_gt(name)
    span = E.load_falls().get(name)
    kategori, _, aspek = C.VIDEOS[name]
    rows, keep = [], {}
    det_out = {d: run_detector(d, small) for d in DETECTORS}
    for d, (boxes, masks, t_det) in det_out.items():
        dm = E.detection_metrics(gt, boxes, n)
        lying = E.lying_recall(gt, boxes, span) if span else float("nan")
        for k in TRACKERS:
            per_frame, fallen, events, t_trk = run_tracker(k, boxes, fps)
            save_tracks(os.path.join(C.OUT, "tracks", f"{name}__{d}__{k}.csv"), per_frame, fallen, fps)
            tm = E.tracking_metrics(gt, per_frame, n, fps)
            fm = E.fall_metrics(events, span, fps)
            row = dict(video=name, kategori=kategori, aspek=aspek, detector=d, tracker=k, frames=n,
                       **dm, **tm, lying_recall=lying, fall_events=len(events), **fm,
                       det_ms=1000 * t_det / n, trk_ms=1000 * t_trk / n,
                       fps=n / (t_det + t_trk))
            rows.append(row)
            if (d, k) == MAIN_CFG:
                keep = (per_frame, fallen)
    if render_video:
        render(name, full, keep[0], keep[1], det_out["FrameDiff"][1], det_out["MOG2"][1], fps,
               os.path.join(C.OUT, "videos", f"{name}_hasil.mp4"))
        mask_sheet(name, small, det_out["FrameDiff"][1], det_out["MOG2"][1],
                   os.path.join(C.OUT, "images", f"mask_{name}.jpg"))
    return rows


def write_metrics(rows):
    path = os.path.join(C.OUT, "metrics.csv")
    old = []
    names = {r["video"] for r in rows}
    if os.path.exists(path):
        with open(path, newline="") as fh:
            old = [r for r in csv.DictReader(fh) if r["video"] not in names]
    allrows = old + rows
    order = list(C.VIDEOS)
    allrows.sort(key=lambda r: (order.index(r["video"]), r["detector"], r["tracker"]))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for r in allrows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    return path


def main(argv):
    render_video = "--no-video" not in argv
    names = [a for a in argv if not a.startswith("--")] or list(C.VIDEOS)
    C.ensure(*(os.path.join(C.OUT, d) for d in ("tracks", "videos", "images", "plots")))
    rows = []
    for name in names:
        t0 = time.perf_counter()
        r = process(name, render_video)
        rows += r
        best = max(r, key=lambda x: x["f1"])
        print(f"{name:22s} {time.perf_counter() - t0:5.1f}s  F1 terbaik {best['f1']:.3f} "
              f"({best['detector']}+{best['tracker']})  jatuh={[x['fall_events'] for x in r]}")
    print("metrik ->", write_metrics(rows))


if __name__ == "__main__":
    main(sys.argv[1:])
