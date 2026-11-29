<div class="sampul" markdown="1">

# Motion Detection & Object Tracking

<p class="sub">dengan analisis tambahan deteksi orang jatuh</p>

Laporan Final Project Computer Vision (P02)

| NIM | Nama |
|---|---|
| 2405315 | Muhammad Randy Kurniawan |
| 2406326 | Zaldi Arifa |
| 2403329 | Rizky Muhammad Ikhsan |
| 2401148 | Daniela Ivanka Maydina Siringoringo |

<img class="logo" src="assets/logo_upi.png">

<p class="kampus">Universitas Pendidikan Indonesia &middot; 2026</p>

</div>

## 1. Pendahuluan

### Latar belakang

Kamera diam di lorong, kelas, atau kamar sering dipakai untuk memantau orang. Sebelum sistem bisa mengenali *apa* yang terjadi, sistem harus tahu *di mana* ada gerakan dan *ke mana* objek itu pergi. Proyek ini mengerjakan bagian tersebut dengan metode klasik OpenCV: frame differencing dan MOG2 untuk deteksi, lalu centroid tracking dan Kalman filter untuk pelacakan.

Kami sengaja membuat skenario yang lebih berat dari sekadar orang lewat kiri ke kanan. Orang di video kami bergerak mendekat ke kamera, berhenti, saling berpapasan, tertutup papan, dan jatuh. Kejadian jatuh kami pakai sebagai analisis tambahan: kalau bbox orang berubah dari tegak ke rebah dan centroid-nya turun cepat, sistem memberi tanda "jatuh".

### Rumusan masalah

1. Seberapa akurat frame differencing dan MOG2 mendeteksi orang pada 12 skenario yang kami rekam?
2. Apakah Kalman filter memperbaiki pelacakan dibanding centroid tracking biasa?
3. Bisakah kejadian jatuh dikenali hanya dari bentuk bbox dan kecepatan vertikal, tanpa salah mengira orang berdiri diam atau lampu berkedip sebagai jatuh?

### Batasan

- Kamera diam, satu sudut pandang, tanpa kalibrasi. Kecepatan dilaporkan dalam piksel/detik.
- Ground truth bbox dibuat semi-otomatis lalu dicek visual (bagian 2.2), bukan dilabeli manual per frame.
- Deteksi jatuh memakai aturan tetap, bukan model yang dilatih.

## 2. Metodologi

### 2.1 Dataset

Kami merekam 12 video dengan HP di tripod setinggi kepala, posisi landscape. File asli berukuran 832×464 piksel, 60 fps, total 7.212 frame (sekitar 2 menit). Videonya kami bagi tiga tingkat:

| Kode | Skenario | Orang | Frame | Yang diuji |
|---|---|---|---|---|
| b01 | jalan biasa kiri ke kanan | 1 | 660 | baseline |
| b02 | jalan miring, mendekat ke kamera | 1 | 435 | ukuran objek berubah |
| b03 | jalan lalu lari | 1 | 348 | kecepatan berubah |
| b04 | jalan, berhenti ±3 s, lanjut | 1 | 603 | objek diam, pembanding negatif jatuh |
| m01 | dua orang berpapasan | 2 | 554 | ID tertukar |
| m02 | tiga orang, arah berbeda | 3 | 370 | multi-objek |
| m03 | lewat di belakang papan biru | 1 | 550 | occlusion |
| m04 | lampu dimatikan-dinyalakan | 1 | 509 | perubahan cahaya |
| e01 | tersandung, jatuh ke depan | 1 | 729 | jatuh dasar |
| e02 | terpeleset ke samping | 1 | 741 | jatuh arah lain |
| e03 | jatuh lalu ditolong orang kedua | 2 | 938 | jatuh + objek menempel |
| e04 | lampu redup, satu lewat, satu jatuh | 2 | 775 | jatuh + gelap + multi-objek |

Saat adegan jatuh, pemain jatuh pelan ke lantai yang dialasi. Akibatnya e02 berakhir dalam posisi duduk meringkuk, bukan rebah. Kami tetap memakai video itu karena justru menguji batas aturan jatuh.

### 2.2 Ground truth

Melabeli 7.212 frame satu per satu terlalu lama, jadi kami membuat ground truth semi-otomatis (`src/annotate.py`) dengan cara yang berbeda dari dua detektor yang diuji:

1. Latar bersih = median temporal semua frame. Orang selalu berpindah, jadi di median dia hilang.
2. Untuk video lampu berkedip (m04), frame dikelompokkan menurut kecerahan, dan tiap kelompok mendapat latar sendiri.
3. Selisih tiap frame terhadap latar → threshold 38 → opening dan closing → kotak.
4. Kami cek hasilnya lewat lembar kontak `results/images/gt_check_*.jpg`. Bagian yang salah (tepi papan yang bergoyang di m03, bayangan di dinding pada m04 dan e04) kami buang lewat `dataset/annotations/koreksi_manual.csv`.

Hasilnya 5.370 kotak. Waktu jatuh kami tandai manual di `jatuh.csv`: frame mulai jatuh, frame menyentuh lantai, dan frame bangun (frame pertama korban berdiri tegak lagi). Keempat label kami cek ulang dengan `src/cek_label.py`.

### 2.3 Pipeline

<img src="../results/images/mask_e03_jatuh_ditolong.jpg" style="width:52%">
<em class="cap">Gambar 1. Frame (kiri), mask FrameDiff (tengah), mask MOG2 (kanan) pada e03.</em>

Setiap frame diperkecil ke 416×232 supaya proses cepat, lalu:

```
frame → FrameDiff / MOG2 → morfologi → kontur → bbox (gabung yang berdekatan)
      → Centroid / Kalman → lintasan, kecepatan px/s, deteksi jatuh
```

**Frame differencing.** Kami memakai selisih tiga frame. Pada 60 fps orang hanya bergeser sedikit per frame, jadi jaraknya 3 frame:

D₁ = |f(t−3) − f(t−6)|,  D₂ = |f(t) − f(t−3)|,  mask = (D₁ > T) ∨ (D₂ > T)

T = 22 + 0,8·|Δmedian|. Suku kedua menaikkan ambang ketika kecerahan seluruh frame bergeser, misalnya saat lampu padam.

**MOG2.** `cv2.createBackgroundSubtractorMOG2` dengan history 400 dan varThreshold 50, deteksi bayangan aktif lalu piksel bayangan (nilai 127) dibuang. Kalau median kecerahan melonjak lebih dari 12 level, learning rate frame itu kami naikkan ke 0,5 supaya model cepat menyesuaikan.

**Morfologi dan bbox.** Opening 3×3 membuang noise, closing elips 9×9 menutup lubang, lalu dilasi persegi 5×21 menyambung kepala, badan, dan kaki yang sering terpisah. Kontur di bawah 350 px dibuang, dan kotak yang bertumpuk atau berjarak di bawah 8 px digabung.

**Centroid tracking.** Deteksi dipasangkan ke track terdekat secara greedy, maksimal 60 px (resolusi kerja). Track yang hilang lebih dari 20 frame dihapus.

**Kalman tracking.** Tiap track punya Kalman filter dengan state (x, y, vx, vy) dan model kecepatan konstan. Pencocokan memakai algoritma Hungarian terhadap posisi *prediksi*. Saat objek tidak terdeteksi, kotak digeser ke posisi prediksi dan tetap dilaporkan sampai 10 frame (garis putus-putus di video hasil).

**Kecepatan.** v = ‖c(t) − c(t−k)‖ · fps / k, dengan c centroid dalam piksel resolusi asli.

### 2.4 Deteksi jatuh

Konsep awal kami memakai tiga syarat. Satu track dianggap jatuh kalau:

1. rasio lebar/tinggi bbox sekarang > 1,0,
2. dalam 1 detik sebelumnya rasionya pernah < 0,6, dan
3. kecepatan turun centroid (selisih 6 frame) pernah > 150 px/s dalam jendela yang sama.

Setelah melihat alarm palsu pada percobaan pertama, kami menambah dua syarat:

4. kotak tidak menempel tepi kiri/kanan frame (orang yang baru masuk frame terlihat terpotong dan melebar), dan saat tegak tingginya minimal 35% tinggi frame,
5. rasio > 1,0 harus bertahan 0,3 detik.

Tabel 6 menunjukkan pengaruh setiap tambahan.

### 2.5 Metrik

| Metrik | Cara hitung |
|---|---|
| Precision, recall, F1 | per frame, deteksi cocok jika IoU ≥ 0,3 dengan kotak GT (greedy) |
| Mean IoU | rata-rata IoU pasangan yang cocok |
| Error posisi | jarak centroid track ke centroid GT (px, resolusi asli) |
| Track coverage | bagian kotak GT yang tertutup track |
| ID switch | berapa kali ID track yang menempel ke satu orang GT berganti |
| Error kecepatan | selisih kecepatan track dan GT (px/s) |
| FPS | frame / (waktu deteksi + tracking) |
| Recall terbaring | recall khusus frame saat korban sudah di lantai |
| Jatuh TP / FP / delay | TP jika kejadian muncul antara 0,5 s sebelum mulai jatuh dan 2 s setelah menyentuh lantai |

Untuk ID switch, kotak GT di tiap frame kami sambungkan dulu menjadi identitas tetap lewat nearest centroid.

## 3. Implementasi

| File | Isi |
|---|---|
| `src/config.py` | path, daftar video, semua parameter |
| `src/detect.py` | FrameDiff, MOG2, morfologi, bbox |
| `src/track.py` | Centroid dan Kalman tracker |
| `src/fall.py` | aturan deteksi jatuh |
| `src/annotate.py` | pembuat ground truth |
| `src/evaluate.py` | semua metrik |
| `src/main.py` | pipeline utama: 12 video × 2 detektor × 2 tracker |
| `src/experiments.py` | sweep parameter detektor dan ablasi aturan jatuh |
| `src/plots.py`, `src/demo.py` | grafik dan video demo |

Hasil `main.py` berupa `results/metrics.csv` (48 baris), data posisi per frame `results/tracks/<video>__<detektor>__<tracker>.csv`, dan video hasil `results/videos/<video>_hasil.mp4`. Video hasil memakai konfigurasi MOG2 + Kalman dan menampilkan ID, lintasan 1,5 detik terakhir, rasio w/h, dua mask kecil di pojok kanan atas, serta pita merah "JATUH TERDETEKSI".

Semua proses jalan di laptop biasa (CPU) tanpa GPU. Pemrosesan 12 video beserta render memakan waktu sekitar 3 menit.

<div class="pecah"></div>

## 4. Hasil dan Pembahasan

### 4.1 Deteksi

<img src="../results/plots/f1_per_video.png">
<em class="cap">Gambar 2. F1 deteksi per video. Garis titik memisahkan basic, menengah, ekstrem.</em>

Tabel 2. Rata-rata 12 video.

| Konfigurasi | Precision | Recall | F1 | Mean IoU | Error posisi (px) | ID switch | FPS |
|---|---|---|---|---|---|---|---|
| FrameDiff + Centroid | 0,71 | 0,82 | 0,75 | 0,71 | 26,8 | 48 | 356 |
| FrameDiff + Kalman | 0,71 | 0,82 | 0,75 | 0,71 | 26,4 | 44 | 351 |
| MOG2 + Centroid | 0,60 | 0,79 | 0,67 | 0,69 | 39,0 | 42 | 115 |
| MOG2 + Kalman | 0,60 | 0,79 | 0,67 | 0,69 | 38,3 | 50 | 115 |

Precision, recall, dan F1 sama untuk kedua tracker karena dihitung dari kotak detektor, sebelum tracking.

FrameDiff unggul di 9 dari 12 video dan berjalan sekitar 3 kali lebih cepat. MOG2 menang di b02 (0,79 vs 0,74), m03 (0,53 vs 0,46), dan tipis di e01. Penyebab utama precision MOG2 yang rendah adalah *ghost*: orang yang sempat berdiri di satu tempat masuk ke model latar, lalu saat dia pergi, tempat kosong itu terbaca sebagai objek. Ghost paling parah di b03 (precision MOG2 0,44) dan m02 (0,58).

Hasil sweep (Gambar 3) mendukung pilihan parameter. FrameDiff dengan ambang 12 sedikit lebih tinggi F1-nya (0,76) daripada ambang 22 (0,75), tapi precision-nya turun di video sulit (m03 0,20 vs 0,31; m04 0,49 vs 0,53), jadi kami tetap memakai 22. Untuk MOG2, history 400 dengan varThreshold 50 memberi F1 tertinggi (0,67). varThreshold 16 menurunkan F1 ke 0,52 karena tekstur lantai dan noise sensor ikut terdeteksi.

<img src="../results/plots/sweep_detektor.png" style="width:85%">
<em class="cap">Gambar 3. F1 rata-rata untuk variasi parameter detektor.</em>

**Kecepatan (b03).** Kecepatan centroid pada b03 naik dari sekitar 150 px/s saat berjalan ke 600 sampai 800 px/s saat berlari (Gambar 4). Lonjakan di awal dan akhir grafik muncul saat orang masuk dan keluar frame: kotaknya terpotong tepi sehingga centroid ikut meloncat. FrameDiff + Kalman mempertahankan satu ID sepanjang video. Error kecepatan rata-rata FrameDiff + Kalman 111 px/s, MOG2 + Kalman 164 px/s.

<img src="../results/plots/b03_jalan_lari_kecepatan.png" style="width:80%">
<em class="cap">Gambar 4. Profil kecepatan b03.</em>

**Objek diam (b04).** Saat orang berhenti ±3 detik, FrameDiff kehilangan dia (recall 0,73) karena tidak ada selisih antar frame. MOG2 lebih tahan (recall 0,85), tapi precision-nya turun karena ghost setelah orang itu pergi.

**Multi-objek (m01, m02).** Dua orang yang berpapasan di m01 masih bisa dipisahkan FrameDiff (F1 0,92), tapi pada m02 tiga orang sempat berdempetan dan detektor membuat satu kotak besar. ID switch MOG2 + Kalman di m02 mencapai 9.

**Occlusion (m03).** Semua konfigurasi gagal di sini (F1 maksimal 0,53). Papan biru sedikit bergoyang dan tepinya terus terbaca sebagai objek, sehingga precision hanya 0,31 sampai 0,38. Recall tetap 0,90 karena orang yang muncul dari balik papan langsung tertangkap lagi.

**Cahaya (m04).** Ini video tersulit untuk tracking. Setiap kali lampu berganti, MOG2 menganggap hampir seluruh frame berubah. Penyesuaian learning rate membantu model pulih, tapi recall tetap 0,54 dan muncul 69 ID berbeda untuk satu orang. FrameDiff lebih baik (F1 0,61) karena ambangnya ikut naik saat kecerahan bergeser.

### 4.2 Tracking: Centroid vs Kalman

<img src="../results/plots/ringkasan_konfigurasi.png">
<em class="cap">Gambar 5. Ringkasan empat konfigurasi.</em>

Kalman menurunkan error posisi sedikit (26,8 → 26,4 px untuk FrameDiff) dan menaikkan track coverage (0,82 → 0,83). Pengaruhnya pada ID switch tidak konsisten: turun dari 48 ke 44 untuk FrameDiff, tapi naik dari 42 ke 50 untuk MOG2. Di m04, Kalman mengurangi ID switch FrameDiff dari 19 ke 14 karena track bertahan saat deteksi putus. Di m02 dengan FrameDiff, Kalman justru menambah switch dari 1 ke 3 karena prediksi gerak lurus salah ketika orang berbelok di dalam blob gabungan. Kenaikan total pada MOG2 paling banyak datang dari b04 (3 ke 7). Dugaan kami, track yang diprediksi terus bergerak saat orang berhenti, lalu menempel ke ghost di dekatnya. Biaya Kalman kecil: FPS turun dari 356 ke 351.

<img src="../results/plots/m02_tiga_orang_lintasan.png" style="width:70%">
<em class="cap">Gambar 6. Lintasan m02 (MOG2 + Kalman). Banyak ID pendek muncul di bagian tengah saat tiga orang berdempetan.</em>

### 4.3 Deteksi jatuh

Tabel 6. Ablasi aturan jatuh, Kalman tracker, dihitung di 12 video (4 jatuh).

| Aturan | FD: TP | FD: FP | MOG2: TP | MOG2: FP |
|---|---|---|---|---|
| 1. rasio saja | 2/4 | 11 | 3/4 | 24 |
| 2. rasio + vy (konsep awal) | 2/4 | 6 | 3/4 | 8 |
| 3. + abaikan tepi frame | 2/4 | 4 | 2/4 | 4 |
| 4. + tinggi minimal saat tegak | 2/4 | 1 | 2/4 | 3 |
| 5. + konfirmasi 0,3 s (final) | 2/4 | 0 | 2/4 | 0 |
| 5 dengan rasio > 0,8 | 2/4 | 1 | 2/4 | 0 |
| 5 dengan vy > 250 px/s | 0/4 | 0 | 0/4 | 0 |

Konsep awal (aturan 2) sudah menangkap 3 dari 4 jatuh dengan MOG2, tapi memberi 8 alarm palsu, sebagian besar di m04 (lampu) dan saat orang baru masuk frame. Setelah semua syarat dipasang, alarm palsu hilang di kedua detektor, termasuk di b04 (berdiri diam) dan m04 (lampu berkedip). Harganya, satu jatuh yang tadinya tertangkap MOG2 hilang. Rata-rata keterlambatan deteksi final 0,23 detik setelah korban menyentuh lantai.

<img src="../results/plots/e01_jatuh_depan_jatuh.png" style="width:88%">
<em class="cap">Gambar 7. e01: rasio bbox naik melewati 1,0 tepat setelah fase jatuh (merah). Segitiga = saat sistem memberi tanda jatuh.</em>

Dua jatuh yang lolos punya penyebab berbeda:

- **e02.** Pemain jatuh ke samping lalu duduk meringkuk. Rasio ground truth paling tinggi hanya 0,73, jadi syarat rasio > 1,0 memang tidak pernah terpenuhi. Menurunkan ambang ke 0,8 juga tidak membantu dan malah memunculkan satu alarm palsu di FrameDiff.
- **e04.** Rasio kotak korban sempat mencapai 0,94. Tepat saat itu orang kedua lewat di depannya, kedua blob menyatu, dan kotaknya kembali tinggi.

Dengan kata lain, aturan berbasis bbox hanya bisa mengenali jatuh yang berakhir rebah dan tidak tertutup orang lain.

### 4.4 Orang yang terbaring diam

<img src="../results/plots/recall_terbaring.png" style="width:65%">
<em class="cap">Gambar 8. Recall detektor saat korban sudah di lantai.</em>

Setelah jatuh, korban hampir tidak bergerak. FrameDiff kehilangan dia karena tidak ada perubahan antar frame (recall 0,33 sampai 0,58). MOG2 juga kehilangan dia pelan-pelan karena model latar menyerap piksel yang diam, terutama di e02 (recall 0,26). Akibatnya status "jatuh" pada video hasil bertahan sebentar lalu hilang, walau orangnya masih di lantai. Gambar 7 menunjukkan hal yang sama: rasio turun lagi di bawah 1,0 sekitar 1 detik setelah jatuh karena kotaknya mengecil.

### 4.5 Keterbatasan

- Ground truth semi-otomatis ikut menggabungkan orang yang berdempetan menjadi satu kotak, sehingga skor m02 dan e03 sedikit terlalu optimis untuk detektor yang juga menggabungkan mereka.
- Hanya ada 4 kejadian jatuh. Angka 2/4 belum cukup untuk menyimpulkan akurasi deteksi jatuh secara umum.
- Kecepatan masih dalam px/s dan bergantung pada jarak orang ke kamera (b02).

## 5. Kesimpulan

Untuk kamera diam di ruangan dengan cahaya normal, frame differencing tiga frame memberi hasil terbaik di proyek ini: F1 rata-rata 0,75 pada 356 FPS. MOG2 lebih tahan saat orang berhenti atau tertutup, tapi menghasilkan ghost dan berjalan 3 kali lebih lambat. Kalman filter sedikit memperbaiki error posisi dan coverage, tapi tidak menyelesaikan masalah utama tracking kami: beberapa orang yang menyatu menjadi satu blob.

Deteksi jatuh dari rasio bbox dan kecepatan vertikal bisa dibuat bebas alarm palsu di 12 video kami, termasuk video berdiri diam dan lampu berkedip. Aturan itu menangkap 2 dari 4 jatuh dengan keterlambatan rata-rata 0,23 detik. Jatuh yang berakhir duduk dan jatuh yang tertutup orang lain tidak tertangkap.

Pengembangan yang paling masuk akal berikutnya:

1. Memisahkan blob gabungan, misalnya dengan watershed atau detektor orang (HOG atau CNN kecil).
2. Membekukan model latar MOG2 di sekitar track yang baru jatuh supaya korban tidak diserap ke latar.
3. Menambah fitur jatuh selain rasio, misalnya tinggi centroid relatif terhadap lantai, supaya posisi duduk setelah jatuh juga terdeteksi.
4. Merekam lebih banyak kejadian jatuh dan non-jatuh (duduk, jongkok, membungkuk) agar ambang bisa dipilih secara statistik.

## 6. Referensi

1. Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*.
2. Zivkovic, Z. (2004). Improved adaptive Gaussian mixture model for background subtraction. *Proc. ICPR*, 2, 28–31.
3. Zivkovic, Z., & van der Heijden, F. (2006). Efficient adaptive density estimation per image pixel for the task of background subtraction. *Pattern Recognition Letters*, 27(7), 773–780.
4. Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering*, 82(1), 35–45.
5. Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Naval Research Logistics Quarterly*, 2(1–2), 83–97.
6. Bewley, A., Ge, Z., Ott, L., Ramos, F., & Upcroft, B. (2016). Simple online and realtime tracking. *Proc. ICIP*, 3464–3468.
7. Mubashir, M., Shao, L., & Seed, L. (2013). A survey on fall detection: Principles and approaches. *Neurocomputing*, 100, 144–152.
8. Dokumentasi OpenCV: `BackgroundSubtractorMOG2`, `KalmanFilter`, `findContours`. https://docs.opencv.org/4.x/
9. Virtanen, P., dkk. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272.
