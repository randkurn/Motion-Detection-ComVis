"""Rakit demo/demo.mp4 dari video hasil + kartu judul.

Transisi antar klip: gambar dipudarkan jadi hitam-putih dulu, lalu gelap,
lalu klip berikutnya muncul dari hitam masih dalam grayscale dan warnanya
kembali pelan-pelan. Kartu judul juga hitam-putih.

    python src/demo.py
"""
import csv
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config as C
from video import Writer

W, H, FPS = 1280, 720, 30
FADE = 14          # frame untuk setiap fase transisi

FONT_DIRS = [r"C:\Windows\Fonts", "/usr/share/fonts/truetype/dejavu", "/Library/Fonts"]
FONTS = {          # peran -> kandidat file (yang pertama ditemukan dipakai)
    "judul":   ["georgiab.ttf", "DejaVuSerif-Bold.ttf"],
    "miring":  ["georgiai.ttf", "DejaVuSerif-Italic.ttf"],
    "kode":    ["consola.ttf", "DejaVuSansMono.ttf"],
    "kodeb":   ["consolab.ttf", "DejaVuSansMono-Bold.ttf"],
    "tebal":   ["impact.ttf", "DejaVuSans-Bold.ttf"],
    "tipis":   ["segoeuil.ttf", "DejaVuSans-ExtraLight.ttf", "DejaVuSans.ttf"],
    "biasa":   ["bahnschrift.ttf", "DejaVuSans.ttf"],
}
_cache = {}

MEMBERS = [
    ("2405315", "Muhammad Randy Kurniawan"),
    ("2406326", "Zaldi Arifa"),
    ("2403329", "Rizky Muhammad Ikhsan"),
    ("2401148", "Daniela Ivanka Maydina Siringoringo"),
]
SECTIONS = {"basic": "BASIC", "menengah": "MENENGAH", "ekstrem": "EKSTREM"}
SECTION_NOTE = {
    "basic": "kecepatan, ukuran berubah, objek diam",
    "menengah": "multi-objek, occlusion, cahaya",
    "ekstrem": "orang jatuh: bbox rebah, vy melonjak, lalu diam",
}


def font(role, size):
    key = (role, size)
    if key not in _cache:
        f = None
        for name in FONTS[role]:
            for d in FONT_DIRS:
                p = os.path.join(d, name)
                if os.path.exists(p):
                    f = ImageFont.truetype(p, size)
                    break
            if f:
                break
        _cache[key] = f or ImageFont.load_default(size)
    return _cache[key]


def card(lines, bg=0):
    """lines: list (teks, role, ukuran, y, align). Return frame BGR hitam-putih."""
    fg = 255 - bg
    img = Image.new("L", (W, H), bg)
    d = ImageDraw.Draw(img)
    for text, role, size, y, align, *shade in lines:
        f = font(role, size)
        tw = d.textlength(text, font=f)
        x = {"tengah": (W - tw) / 2, "kiri": 110}[align]
        col = shade[0] if shade else fg
        d.text((x, y), text, font=f, fill=col)
    g = np.array(img)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def gray(f):
    return cv2.cvtColor(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def mix(a, b, t):
    return cv2.addWeighted(a, 1 - t, b, t, 0)


def fit(f):
    h, w = f.shape[:2]
    s = min(W / w, H / h)
    nw, nh = int(w * s), int(h * s)
    out = np.zeros((H, W, 3), np.uint8)
    x0, y0 = (W - nw) // 2, (H - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(f, (nw, nh))
    return out


class Reel:
    def __init__(self, path):
        self.w = Writer(path, FPS, (W, H))
        self.last = np.zeros((H, W, 3), np.uint8)

    def put(self, f):
        self.w.write(f)
        self.last = f

    def hold(self, f, sec):
        for _ in range(int(sec * FPS)):
            self.put(f)

    def fade_out(self):
        """warna -> hitam-putih -> hitam"""
        src = self.last
        for i in range(1, FADE + 1):
            self.put(mix(src, gray(src), i / FADE))
        g = gray(src)
        black = np.zeros_like(g)
        for i in range(1, FADE + 1):
            self.put(mix(g, black, i / FADE))

    def fade_in(self, first):
        """hitam -> hitam-putih (frame pertama berikutnya)"""
        black = np.zeros_like(first)
        g = gray(first)
        for i in range(1, FADE + 1):
            self.put(mix(black, g, i / FADE))

    def clip(self, frames):
        """Klip mulai grayscale lalu warnanya kembali dalam ~1 detik."""
        self.fade_in(frames[0])
        ramp = FPS
        for i, f in enumerate(frames):
            self.put(mix(gray(f), f, min(1.0, i / ramp)))
        self.fade_out()

    def show_card(self, c, sec):
        self.fade_in(c)
        self.hold(c, sec)
        self.fade_out()

    def close(self):
        self.w.close()


def read_result(name, step=2):
    cap = cv2.VideoCapture(os.path.join(C.OUT, "videos", f"{name}_hasil.mp4"))
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:           # 60 fps -> 30 fps, durasi tetap
            frames.append(fit(f))
        i += 1
    cap.release()
    return frames


def metrics():
    out = {}
    path = os.path.join(C.OUT, "metrics.csv")
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            out[(r["video"], r["detector"], r["tracker"])] = r
    return out


def opening():
    lines = [
        ("Final Project Computer Vision  /  P02", "kode", 24, 150, "tengah", 170),
        ("Motion Detection & Tracking", "judul", 58, 200, "tengah"),
        ("dengan deteksi orang jatuh", "miring", 34, 278, "tengah", 200),
    ]
    y = 390
    for nim, nama in MEMBERS:
        lines.append((f"{nim}   {nama}", "tipis", 26, y, "tengah"))
        y += 40
    lines.append(("12 video  -  FrameDiff vs MOG2  -  Centroid vs Kalman", "kode", 20, 620, "tengah", 150))
    return card(lines)


def section(kind):
    return card([
        (SECTIONS[kind], "tebal", 120, 240, "tengah", 0),
        (SECTION_NOTE[kind], "miring", 30, 410, "tengah", 60),
    ], bg=255)


def video_card(name, m):
    kategori, desk, aspek = C.VIDEOS[name]
    fd = m[(name, "FrameDiff", "Kalman")]
    mg = m[(name, "MOG2", "Kalman")]
    lines = [
        (name, "kodeb", 46, 190, "kiri"),
        (desk, "miring", 32, 260, "kiri", 210),
        (f"uji: {aspek}", "biasa", 24, 312, "kiri", 150),
        ("               F1     err(px)  ID-sw  jatuh", "kode", 22, 420, "kiri", 140),
        (f"FrameDiff    {float(fd['f1']):.2f}   {float(fd['position_error']):6.1f}   {fd['id_switches']:>4}   "
         f"{fd['fall_events']:>4}", "kode", 22, 456, "kiri"),
        (f"MOG2         {float(mg['f1']):.2f}   {float(mg['position_error']):6.1f}   {mg['id_switches']:>4}   "
         f"{mg['fall_events']:>4}", "kode", 22, 490, "kiri"),
        ("video di bawah: MOG2 + Kalman, inset = mask FD | MOG2", "tipis", 20, 600, "kiri", 120),
    ]
    return card(lines)


def closing(m):
    def avg(det, trk, key):
        xs = [float(r[key]) for (v, d, t), r in m.items() if d == det and t == trk]
        return sum(xs) / len(xs)

    def falls(det):
        rs = [r for (v, d, t), r in m.items() if d == det and t == "Kalman"]
        tp = sum(int(r["fall_tp"]) for r in rs)
        fp = sum(int(r["fall_fp"]) for r in rs)
        return tp, fp

    lines = [("Ringkasan", "judul", 54, 120, "kiri")]
    y = 230
    for det in ("FrameDiff", "MOG2"):
        for trk in ("Centroid", "Kalman"):
            lines.append((f"{det:<10}+ {trk:<9} F1 {avg(det, trk, 'f1'):.2f}   "
                          f"{avg(det, trk, 'fps'):5.0f} fps", "kode", 26, y, "kiri"))
            y += 42
    y += 30
    for det in ("FrameDiff", "MOG2"):
        tp, fp = falls(det)
        lines.append((f"jatuh ({det}): {tp}/4 tertangkap, {fp} alarm palsu", "biasa", 28, y, "kiri", 220))
        y += 44
    lines.append(("kode & data: github.com/randkurn/Motion-Detection-ComVis", "tipis", 22, 640, "kiri", 140))
    return card(lines)


def main():
    m = metrics()
    C.ensure(os.path.join(C.ROOT, "demo"))
    out = os.path.join(C.ROOT, "demo", "demo.mp4")
    reel = Reel(out)
    reel.show_card(opening(), 4.0)
    current = None
    for name, (kind, _, _) in C.VIDEOS.items():
        if kind != current:
            reel.show_card(section(kind), 1.6)
            current = kind
        reel.show_card(video_card(name, m), 2.6)
        reel.clip(read_result(name))
        print("  +", name)
    reel.show_card(closing(m), 6.0)
    reel.close()
    print("demo ->", out)


if __name__ == "__main__":
    main()
