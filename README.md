# Motion Detection & Object Tracking + Deteksi Jatuh

Final Project Computer Vision, topik **P02**. Kami mendeteksi orang yang bergerak di video kamera diam, melacak lintasannya, lalu mencoba mengenali kapan seseorang jatuh hanya dari bentuk bounding box dan kecepatan vertikalnya.

Soal tugas aslinya ada di [TUGAS.md](TUGAS.md).

| NIM | Nama |
|---|---|
| 2405315 | Muhammad Randy Kurniawan |
| 2406326 | Zaldi Arifa |
| 2403329 | Rizky Muhammad Ikhsan |
| 2401148 | Daniela Ivanka Maydina Siringoringo |

## Yang kami bandingkan

- Deteksi gerakan: **frame differencing** (selisih tiga frame) vs **MOG2**
- Tracking: **centroid** (nearest, greedy) vs **Kalman filter** (kecepatan konstan + Hungarian)
- Tambahan: **deteksi jatuh** dari rasio lebar/tinggi bbox dan kecepatan turun centroid

## Dataset

12 video rekaman sendiri, HP di tripod, 832×464, 60 fps, total 7.212 frame. Orangnya bergerak ke segala arah, tidak cuma kiri ke kanan.

| Basic | Menengah | Ekstrem |
|---|---|---|
| b01 jalan normal | m01 dua orang berpapasan | e01 jatuh ke depan |
| b02 jalan diagonal, mendekat | m02 tiga orang | e02 jatuh ke samping |
| b03 jalan lalu lari | m03 lewat di belakang papan | e03 jatuh lalu ditolong |
| b04 berhenti di tengah | m04 lampu dinyalakan-dimatikan | e04 jatuh di ruangan redup |

Ground truth bbox ada di `dataset/annotations/`. Kami membuatnya semi-otomatis (median latar), lalu mengecek dan mengoreksinya secara visual. Waktu kejadian jatuh dilabeli manual di `jatuh.csv`.

## Struktur

```text
├── src/
│   ├── main.py          # pipeline utama, jalankan ini
│   ├── config.py        # path & parameter
│   ├── detect.py        # FrameDiff, MOG2
│   ├── track.py         # Centroid, Kalman
│   ├── fall.py          # aturan deteksi jatuh
│   ├── evaluate.py      # metrik
│   ├── annotate.py      # pembuat ground truth
│   ├── cek_label.py     # cek visual ground truth & label jatuh
│   ├── experiments.py   # sweep parameter & ablasi aturan jatuh
│   ├── plots.py         # grafik
│   └── demo.py          # video demo
├── dataset/
│   ├── raw/             # 12 video
│   └── annotations/     # bbox per frame, label jatuh, koreksi manual
├── results/
│   ├── metrics.csv      # 12 video x 2 detektor x 2 tracker
│   ├── fall_rules.csv   # ablasi aturan jatuh
│   ├── sweep_detector.csv
│   ├── tracks/          # posisi & kecepatan per frame
│   ├── videos/          # video hasil (bbox, lintasan, tanda jatuh)
│   ├── images/          # mask & lembar cek ground truth
│   └── plots/
├── report/laporan.pdf
├── presentation/presentasi.pdf
└── demo/demo.mp4
```

## Cara menjalankan

Python 3.10 ke atas.

```bash
pip install -r requirements.txt

python src/main.py                    # semua video, sekitar 3 menit di laptop
python src/main.py e01_jatuh_depan    # satu video saja
python src/main.py --no-video         # metrik saja tanpa render

python src/experiments.py fall        # ablasi aturan jatuh
python src/experiments.py sweep       # variasi parameter detektor (lama, ~10 menit)
python src/plots.py
python src/demo.py
```

`imageio-ffmpeg` dipakai untuk mengubah video hasil ke H.264 supaya bisa diputar di browser. Tanpa paket itu, video tetap ditulis dalam format mp4v.

### Cek ground truth dan label jatuh

```bash
python src/cek_label.py e01_jatuh_depan             # putar video dengan kotak GT dan fase jatuh
python src/cek_label.py e01_jatuh_depan --lembar    # simpan 6 frame kunci ke results/images/
```

Saat diputar: spasi untuk jeda, `d`/`a` maju/mundur satu frame, `w`/`s` lompat 30 frame, `q` keluar. Kalau kotak hijau meleset, tambahkan baris di `dataset/annotations/koreksi_manual.csv` lalu jalankan `python src/annotate.py <video>`. Kalau frame jatuh tidak pas, ubah angkanya di `jatuh.csv`. Setelah itu jalankan ulang `main.py` supaya metriknya ikut berubah.

Laporan dan slide dibangun dari `report/laporan.md` dan `presentation/make_slides.py`, lalu dicetak ke PDF lewat Edge/Chrome:

```bash
python presentation/make_slides.py
python report/build.py
```

## Hasil singkat

Rata-rata 12 video:

| Konfigurasi | F1 | Error posisi (px) | ID switch | FPS |
|---|---|---|---|---|
| FrameDiff + Centroid | 0,75 | 26,8 | 48 | 356 |
| FrameDiff + Kalman | 0,75 | 26,4 | 44 | 351 |
| MOG2 + Centroid | 0,67 | 39,0 | 42 | 115 |
| MOG2 + Kalman | 0,67 | 38,3 | 50 | 115 |

- FrameDiff unggul di 9 dari 12 video dan sekitar 3 kali lebih cepat. MOG2 lebih baik saat orang mendekat ke kamera (b02) dan saat tertutup papan (m03), tapi sering meninggalkan "ghost".
- Kalman sedikit menurunkan error posisi. Pengaruhnya ke ID switch tidak konsisten.
- Aturan jatuh final menangkap **2 dari 4** kejadian jatuh dengan **0 alarm palsu** di 12 video, rata-rata 0,23 detik setelah korban menyentuh lantai. Konsep awal (rasio + kecepatan saja) masih memberi 6 sampai 8 alarm palsu.
- Jatuh yang lolos: e02 (berakhir duduk, rasio bbox tidak pernah lewat 1,0) dan e04 (korban tertutup orang yang lewat).
- Orang yang terbaring diam cepat hilang dari mask. Recall saat terbaring hanya 26 sampai 61%.

Pembahasan lengkap ada di [report/laporan.pdf](report/laporan.pdf).

## Catatan

- Kecepatan dalam piksel/detik, kamera tidak dikalibrasi.
- Jumlah kejadian jatuh baru 4, jadi angka deteksi jatuh belum bisa digeneralisasi.
