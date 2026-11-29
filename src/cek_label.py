"""Cek ground truth dan label jatuh secara visual.

    python src/cek_label.py e01_jatuh_depan            # putar video + kotak GT
    python src/cek_label.py e01_jatuh_depan --lembar   # simpan gambar 6 frame kunci

Tombol saat video diputar:
    spasi  jeda / lanjut        d / a  maju / mundur 1 frame
    w / s  maju / mundur 30     q      keluar

Kotak hijau = ground truth dari dataset/annotations/<video>.csv.
Pita atas menunjukkan fase dari jatuh.csv: SEBELUM, JATUH, DI LANTAI, SESUDAH BANGUN.
Kalau kotak meleset, tambahkan baris di koreksi_manual.csv lalu jalankan ulang annotate.py.
Kalau frame jatuh tidak pas, ubah angkanya langsung di jatuh.csv.
"""
import os
import sys

import cv2
import numpy as np

import config as C
import evaluate as E
from video import fps_of, read_frames

FASE_WARNA = {"SEBELUM": (90, 90, 90), "JATUH": (0, 0, 200),
              "DI LANTAI": (0, 120, 220), "SESUDAH BANGUN": (60, 140, 60)}


def fase(f, span):
    if span is None:
        return None
    mulai, lantai, bangun = span
    if f < mulai:
        return "SEBELUM"
    if f < lantai:
        return "JATUH"
    if f < bangun:
        return "DI LANTAI"
    return "SESUDAH BANGUN"


def gambar(frame, f, gt, span, fps):
    img = frame.copy()
    for x, y, w, h in gt.get(f, []):
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 220, 0), 2)
        cv2.putText(img, f"w/h {w / max(h, 1):.2f}", (x + 3, y + 18),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 220, 0), 2)
    label = fase(f, span)
    if label:
        cv2.rectangle(img, (0, 0), (img.shape[1], 30), FASE_WARNA[label], -1)
        cv2.putText(img, label, (10, 22), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
    cv2.putText(img, f"frame {f}  t={f / fps:.2f}s", (img.shape[1] - 240, 22),
                cv2.FONT_HERSHEY_PLAIN, 1.3, (255, 255, 255), 2)
    return img


def lembar(name, frames, gt, span, fps):
    if span:
        m, l, b = span
        idx = [m - 30, m, (m + l) // 2, l, l + 60, b]
    else:
        idx = list(np.linspace(0, len(frames) - 1, 6).astype(int))
    idx = [min(max(i, 0), len(frames) - 1) for i in idx]
    tiles = [cv2.resize(gambar(frames[i], i, gt, span, fps), (416, 232)) for i in idx]
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    out = os.path.join(C.OUT, "images", f"cek_label_{name}.jpg")
    cv2.imwrite(out, sheet)
    print("->", out)


def putar(name, frames, gt, span, fps):
    f, jalan = 0, True
    win = f"cek {name}"
    while True:
        cv2.imshow(win, gambar(frames[f], f, gt, span, fps))
        k = cv2.waitKey(int(1000 / fps) if jalan else 0) & 0xFF
        if k == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord(" "):
            jalan = not jalan
        elif k == ord("d"):
            f, jalan = f + 1, False
        elif k == ord("a"):
            f, jalan = f - 1, False
        elif k == ord("w"):
            f += 30
        elif k == ord("s"):
            f -= 30
        elif jalan:
            f += 1
        f = min(max(f, 0), len(frames) - 1)
    cv2.destroyAllWindows()


def main(argv):
    names = [a for a in argv if not a.startswith("--")]
    if not names:
        sys.exit(__doc__)
    for name in names:
        path = C.raw_path(name)
        frames, fps = read_frames(path), fps_of(path)
        gt = E.load_gt(name)
        span = E.load_falls().get(name)
        if "--lembar" in argv:
            lembar(name, frames, gt, span, fps)
        else:
            putar(name, frames, gt, span, fps)


if __name__ == "__main__":
    main(sys.argv[1:])
