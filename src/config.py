"""Path, daftar video, dan parameter yang dipakai bersama oleh semua skrip."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "dataset", "raw")
ANNOT = os.path.join(ROOT, "dataset", "annotations")
OUT = os.path.join(ROOT, "results")

# Video asli 832x464 @60fps. Semua proses jalan di setengah resolusi supaya cepat;
# koordinat di CSV hasil dikalikan SCALE lagi agar kembali ke ukuran asli.
WORK_W, WORK_H = 416, 232
SCALE = 2.0

# nama file -> (kategori, deskripsi singkat, aspek yang diuji)
VIDEOS = {
    "b01_jalan_normal":    ("basic",    "jalan biasa kiri ke kanan",               "baseline"),
    "b02_jalan_diagonal":  ("basic",    "jalan miring, mendekat ke kamera",         "ukuran objek berubah"),
    "b03_jalan_lari":      ("basic",    "jalan lalu lari",                          "kecepatan berubah"),
    "b04_diam_berdiri":    ("basic",    "jalan, berhenti ~3 s, lanjut",             "objek diam"),
    "m01_dua_silang":      ("menengah", "dua orang berpapasan",                     "ID tertukar"),
    "m02_tiga_orang":      ("menengah", "tiga orang, arah berbeda",                 "multi-objek"),
    "m03_occlusion_papan": ("menengah", "lewat di belakang papan",                  "occlusion"),
    "m04_lampu_berkedip":  ("menengah", "lampu dimatikan-nyalakan",                 "perubahan cahaya"),
    "e01_jatuh_depan":     ("ekstrem",  "tersandung, jatuh ke depan",               "deteksi jatuh"),
    "e02_jatuh_samping":   ("ekstrem",  "terpeleset ke samping",                    "jatuh arah lain"),
    "e03_jatuh_ditolong":  ("ekstrem",  "jatuh lalu ditolong orang kedua",          "jatuh + objek menempel"),
    "e04_jatuh_redup":     ("ekstrem",  "lampu redup, satu lewat, satu jatuh",      "jatuh + gelap + multi"),
}

# ---- deteksi ----
MIN_BLOB = 350          # luas kontur minimum (px, di resolusi kerja)
DIFF_THRESH = 22        # ambang frame differencing
MOG2_HISTORY = 400       # hasil sweep: 400/50 paling tinggi F1-nya
MOG2_VAR = 50

# ---- tracking ----
MAX_JUMP = 60           # jarak centroid maks (px kerja) agar dianggap objek yang sama
MAX_MISSING = 20        # frame boleh hilang sebelum track dibuang

# ---- deteksi jatuh ----
FALL_RATIO_UP = 0.6     # w/h sebelum jatuh harus di bawah ini (badan tegak)
FALL_RATIO_DOWN = 1.0   # w/h sesudah jatuh harus di atas ini (badan rebah)
FALL_WINDOW_S = 1.0     # perubahan rasio harus terjadi dalam jendela ini
FALL_VY = 150           # kecepatan turun centroid minimum (px/s, resolusi asli)


def raw_path(name):
    return os.path.join(RAW, name + ".mp4")


def ensure(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)
