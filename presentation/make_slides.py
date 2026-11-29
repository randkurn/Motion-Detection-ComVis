"""Bikin presentation/slide.html dari hasil di results/. Lalu cetak ke PDF dengan
    python report/build.py slide
"""
import csv
import os
import sys
from collections import defaultdict

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import config as C  # noqa: E402

RES = "../results"


def rows(name):
    with open(os.path.join(ROOT, "results", name), newline="") as fh:
        return list(csv.DictReader(fh))


def thumbs():
    d = os.path.join(HERE, "assets")
    os.makedirs(d, exist_ok=True)
    for v in C.VIDEOS:
        cap = cv2.VideoCapture(C.raw_path(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.45))
        ok, f = cap.read()
        cap.release()
        cv2.imwrite(os.path.join(d, v + ".jpg"), cv2.resize(f, (320, 178)), [cv2.IMWRITE_JPEG_QUALITY, 82])


def slide(body, cls=""):
    return f'<section class="s {cls}">{body}</section>\n'


def main():
    thumbs()
    m = rows("metrics.csv")
    rules = rows("fall_rules.csv")
    agg = defaultdict(list)
    for r in m:
        agg[(r["detector"], r["tracker"])].append(r)

    def mean(k, key):
        xs = [float(r[key]) for r in agg[k] if r[key] not in ("", "nan")]
        return sum(xs) / len(xs)

    S = []
    S.append(slide("""
<p class="kecil">FINAL PROJECT COMPUTER VISION &middot; P02</p>
<h1>Motion Detection<br>&amp; Object Tracking</h1>
<p class="miring">plus deteksi orang jatuh dari bentuk bbox dan kecepatan vertikal</p>
<table class="anggota">
<tr><td>2405315</td><td>Muhammad Randy Kurniawan</td></tr>
<tr><td>2406326</td><td>Zaldi Arifa</td></tr>
<tr><td>2403329</td><td>Rizky Muhammad Ikhsan</td></tr>
<tr><td>2401148</td><td>Daniela Ivanka Maydina Siringoringo</td></tr>
</table>""", "hitam judul"))

    S.append(slide("""
<h2>Apa yang kami kerjakan</h2>
<div class="dua">
<div><p class="label">WAJIB</p>
<ul><li>Rekam &ge; 10 video, deteksi gerakan, bbox, tracking</li>
<li>Bandingkan <b>FrameDiff vs MOG2</b> dan dua konfigurasi tracking</li>
<li>Uji cahaya, kecepatan, occlusion</li></ul></div>
<div><p class="label">TAMBAHAN KAMI</p>
<ul><li>Orang bergerak ke segala arah, tidak hanya kiri&ndash;kanan</li>
<li><b>Deteksi jatuh</b>: bbox berubah dari tegak ke rebah + centroid turun cepat</li>
<li>Cek apakah orang yang terbaring diam masih terdeteksi</li></ul></div>
</div>"""))

    grid = "".join(f'<figure><img src="assets/{v}.jpg"><figcaption>{v}</figcaption></figure>' for v in C.VIDEOS)
    S.append(slide(f"""
<h2>Dataset: 12 video, 3 tingkat</h2>
<div class="grid">{grid}</div>
<p class="kecil">HP di tripod, 832&times;464, 60 fps. Total {sum(int(r['frames']) for r in m) // 4} frame.
Ground truth bbox semi-otomatis (median latar) lalu dicek manual.</p>"""))

    S.append(slide("""
<h2>Pipeline</h2>
<div class="alur">
<span>frame<br><i>resize &frac12;</i></span><b>&rarr;</b>
<span>FrameDiff<br>/ MOG2</span><b>&rarr;</b>
<span>morfologi<br>+ kontur</span><b>&rarr;</b>
<span>bbox<br><i>gabung yang dekat</i></span><b>&rarr;</b>
<span>Centroid<br>/ Kalman</span><b>&rarr;</b>
<span>lintasan, px/s,<br>deteksi jatuh</span>
</div>
<div class="dua kecil">
<div><p class="label">FRAMEDIFF</p><p>Selisih tiga frame berjarak 3. Ambang naik otomatis kalau kecerahan global berubah.</p></div>
<div><p class="label">MOG2</p><p>history 400, varThreshold 50 (hasil sweep), bayangan dibuang. Learning rate dipercepat saat lampu berubah.</p></div>
</div>
<div class="dua kecil">
<div><p class="label">CENTROID</p><p>Greedy nearest centroid, maks 60 px.</p></div>
<div><p class="label">KALMAN</p><p>Kecepatan konstan + Hungarian. Track tetap jalan &le; 10 frame saat objek hilang.</p></div>
</div>"""))

    S.append(slide(f"""
<h2>Mask kedua detektor</h2>
<img class="lebar" src="{RES}/images/mask_m04_lampu_berkedip.jpg">
<p class="kecil">kiri: frame &middot; tengah: FrameDiff &middot; kanan: MOG2 &nbsp;(m04, lampu dinyalakan-dimatikan)</p>"""))

    S.append(slide(f"""
<h2>F1 deteksi per video</h2>
<img class="lebar" src="{RES}/plots/f1_per_video.png">"""))

    tbl = "".join(
        f"<tr><td>{d} + {t}</td><td>{mean((d, t), 'precision'):.2f}</td><td>{mean((d, t), 'recall'):.2f}</td>"
        f"<td>{mean((d, t), 'f1'):.2f}</td><td>{mean((d, t), 'position_error'):.1f}</td>"
        f"<td>{sum(int(r['id_switches']) for r in agg[(d, t)])}</td><td>{mean((d, t), 'fps'):.0f}</td></tr>"
        for d in ("FrameDiff", "MOG2") for t in ("Centroid", "Kalman"))
    S.append(slide(f"""
<h2>Rata-rata 12 video</h2>
<table class="angka"><tr><th>konfigurasi</th><th>P</th><th>R</th><th>F1</th><th>err px</th><th>ID sw</th><th>FPS</th></tr>{tbl}</table>
<img class="sedang" src="{RES}/plots/ringkasan_konfigurasi.png">"""))

    S.append(slide(f"""
<h2>Lintasan</h2>
<div class="dua"><img src="{RES}/plots/m02_tiga_orang_lintasan.png"><img src="{RES}/plots/e03_jatuh_ditolong_lintasan.png"></div>
<div class="dua"><img src="{RES}/plots/b03_jalan_lari_kecepatan.png"><img src="{RES}/plots/m03_occlusion_papan_lintasan.png"></div>"""))

    S.append(slide(f"""
<h2>Deteksi jatuh</h2>
<div class="dua">
<div><ol class="aturan">
<li>rasio w/h &gt; 1,0 (rebah)</li>
<li>&le; 1 s sebelumnya rasio &lt; 0,6 dan tinggi &ge; 35% frame</li>
<li>kecepatan turun centroid &gt; 150 px/s</li>
<li>kotak tidak menempel tepi frame</li>
<li>rebah bertahan 0,3 s</li></ol>
<p class="kecil">Nomor 1&ndash;3 dari konsep awal. Nomor 4&ndash;5 kami tambah setelah melihat alarm palsu.</p></div>
<img src="{RES}/plots/e01_jatuh_depan_jatuh.png"></div>"""))

    rt = "".join(f"<tr><td>{r['aturan']}</td><td>{r['TP']}/4</td><td>{r['FP']}</td><td>{r['delay_rata2_s']}</td></tr>"
                 for r in rules if r["detector"] == "FrameDiff")
    rt2 = "".join(f"<tr><td>{r['aturan']}</td><td>{r['TP']}/4</td><td>{r['FP']}</td><td>{r['delay_rata2_s']}</td></tr>"
                  for r in rules if r["detector"] == "MOG2")
    S.append(slide(f"""
<h2>Ablasi aturan jatuh</h2>
<div class="dua kecil">
<div><p class="label">FRAMEDIFF + KALMAN</p><table class="angka"><tr><th>aturan</th><th>TP</th><th>FP</th><th>delay s</th></tr>{rt}</table></div>
<div><p class="label">MOG2 + KALMAN</p><table class="angka"><tr><th>aturan</th><th>TP</th><th>FP</th><th>delay s</th></tr>{rt2}</table></div>
</div>
<p class="kecil">FP dihitung di 12 video, termasuk b04 (berdiri diam) sebagai pembanding negatif.</p>"""))

    S.append(slide(f"""
<h2>Yang jatuh lalu diam</h2>
<div class="dua"><img src="{RES}/plots/recall_terbaring.png"><img src="{RES}/plots/e02_jatuh_samping_jatuh.png"></div>
<p class="kecil">Orang yang terbaring tidak bergerak hilang dari FrameDiff dan pelan-pelan diserap MOG2 ke latar.
e02 berakhir duduk meringkuk: rasio ground truth maksimal 0,73, jadi syarat rasio &gt; 1,0 tidak pernah terpenuhi.</p>"""))

    S.append(slide("""
<h2>Kesimpulan</h2>
<ul class="besar">
<li>FrameDiff menang di 9 dari 12 video dan 3&times; lebih cepat. MOG2 menang di b02 (mendekat ke kamera), m03 (occlusion), dan tipis di e01.</li>
<li>Kalman menurunkan ID switch di FrameDiff (48 &rarr; 44), tapi menaikkannya di MOG2 (42 &rarr; 50). Saat dua orang menyatu jadi satu blob, tracker apa pun ikut salah.</li>
<li>Aturan jatuh final: 2 dari 4 jatuh tertangkap, 0 alarm palsu di 12 video. Yang lolos: jatuh ke posisi duduk (e02) dan jatuh yang tertutup orang lewat (e04).</li>
<li>Orang yang terbaring diam cepat hilang dari mask: recall saat terbaring hanya 26&ndash;61%.</li>
</ul>
<p class="kecil">kode, data, dan video: github.com/randkurn/Motion-Detection-ComVis</p>""", "hitam"))

    css = open(os.path.join(HERE, "slide.css"), encoding="utf-8").read()
    html = f"""<!doctype html><html lang="id"><head><meta charset="utf-8"><title>Presentasi P02</title>
<style>{css}</style></head><body>
{''.join(S)}</body></html>"""
    with open(os.path.join(HERE, "slide.html"), "w", encoding="utf-8") as fh:
        fh.write(html)
    print("->", os.path.join(HERE, "slide.html"))


if __name__ == "__main__":
    main()
