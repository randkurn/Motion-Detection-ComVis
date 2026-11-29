"""Deteksi jatuh dari riwayat bbox satu track.

Sebuah track dianggap jatuh kalau (semua satuan resolusi asli):
  a) rasio w/h sekarang > FALL_RATIO_DOWN                (badan rebah)
  b) dalam FALL_WINDOW_S terakhir pernah rasio < FALL_RATIO_UP
     dengan tinggi kotak >= MIN_STAND_H x tinggi frame  (sebelumnya tegak & utuh)
  c) di jendela yang sama kecepatan turun centroid (selisih 6 frame)
     pernah > FALL_VY px/s
  d) kotak tidak menempel tepi kiri/kanan frame          (orang terpotong)
  e) kondisi (a) bertahan CONFIRM_S detik                 (bukan kedipan sesaat)
Satu track hanya boleh memicu satu kejadian tiap 3 detik.
"""
from collections import defaultdict, deque

import config as C

MIN_STAND_H = 0.35
EDGE = 6
CONFIRM_S = 0.3


class FallDetector:
    def __init__(self, fps, frame_w=832, frame_h=464, ratio_up=C.FALL_RATIO_UP,
                 ratio_down=C.FALL_RATIO_DOWN, window_s=C.FALL_WINDOW_S, vy_min=C.FALL_VY,
                 use_vy=True, use_edge=True, min_stand_h=MIN_STAND_H, confirm_s=CONFIRM_S):
        self.fps = fps
        self.W, self.H = frame_w, frame_h
        self.n = max(2, int(round(window_s * fps)))
        self.hist = defaultdict(lambda: deque(maxlen=self.n + 6))
        self.ratio_up, self.ratio_down, self.vy_min = ratio_up, ratio_down, vy_min
        self.use_vy, self.use_edge = use_vy, use_edge
        self.min_stand_h = min_stand_h
        self.confirm = int(round(confirm_s * fps))
        self.pending = {}       # tid -> frame saat syarat a-d pertama terpenuhi
        self.last_event = {}
        self.events = []        # (frame, track_id)
        self.fallen = {}        # tid -> frame kejadian (selama masih rebah)

    def update(self, frame_idx, tracks):
        """tracks: list (tid, (x,y,w,h), predicted). Return set tid yang sedang berstatus jatuh."""
        active = set()
        for tid, (x, y, w, h), predicted in tracks:
            if predicted or h <= 0:
                continue
            ratio = w / h
            self.hist[tid].append((frame_idx, ratio, y + h / 2.0, h))
            at_edge = self.use_edge and (x <= EDGE or x + w >= self.W - EDGE)

            if tid in self.pending:
                if ratio <= self.ratio_down or at_edge:
                    del self.pending[tid]
                elif frame_idx - self.pending[tid] >= self.confirm:
                    del self.pending[tid]
                    self.events.append((frame_idx, tid))
                    self.last_event[tid] = frame_idx
                    self.fallen[tid] = frame_idx
            elif not at_edge and self._candidate(tid, frame_idx):
                self.pending[tid] = frame_idx
                if self.confirm == 0:
                    del self.pending[tid]
                    self.events.append((frame_idx, tid))
                    self.last_event[tid] = frame_idx
                    self.fallen[tid] = frame_idx

            if tid in self.fallen:
                if ratio < 0.8:          # sudah berdiri lagi
                    del self.fallen[tid]
                else:
                    active.add(tid)
        return active

    def _candidate(self, tid, f):
        hist = self.hist[tid]
        if len(hist) < 8:
            return False
        if f - self.last_event.get(tid, -10 ** 9) < 3 * self.fps:
            return False
        if hist[-1][1] <= self.ratio_down:
            return False
        window = [h for h in hist if f - h[0] <= self.n]
        upright = [h for h in window
                   if h[1] < self.ratio_up and h[3] >= self.min_stand_h * self.H]
        if not upright:
            return False
        if not self.use_vy:
            return True
        return self.peak_vy(window) >= self.vy_min

    def peak_vy(self, window, step=6):
        best = 0.0
        for a, b in zip(window, window[step:]):
            dt = (b[0] - a[0]) / self.fps
            if dt > 0:
                best = max(best, (b[2] - a[2]) / dt)
        return best
