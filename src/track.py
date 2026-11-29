"""Dua konfigurasi tracking.

* Centroid : pasangkan deteksi ke track terdekat secara greedy (jarak centroid).
* Kalman   : setiap track punya Kalman filter kecepatan konstan. Pencocokan pakai
             Hungarian (scipy) dengan biaya jarak ke posisi *prediksi*, jadi track
             tetap jalan beberapa frame walau objek tertutup.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import config as C


def centroid(b):
    x, y, w, h = b
    return x + w / 2.0, y + h / 2.0


class Track:
    def __init__(self, tid, box, frame_idx, use_kalman):
        self.id = tid
        self.box = box
        self.miss = 0
        self.age = 1
        self.born = frame_idx
        self.kf = None
        if use_kalman:
            kf = cv2.KalmanFilter(4, 2)
            kf.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1],
                                            [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
            kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
            kf.processNoiseCov = np.diag([1, 1, 4, 4]).astype(np.float32) * 0.05
            kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4
            cx, cy = centroid(box)
            kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
            kf.errorCovPost = np.eye(4, dtype=np.float32) * 10
            self.kf = kf

    def predict(self):
        if self.kf is None:
            return centroid(self.box)
        p = self.kf.predict()
        return float(p[0, 0]), float(p[1, 0])

    def update(self, box):
        self.box = box
        self.miss = 0
        self.age += 1
        if self.kf is not None:
            cx, cy = centroid(box)
            self.kf.correct(np.array([[cx], [cy]], np.float32))

    def coast(self):
        """Objek tidak terdeteksi: geser kotak ke posisi prediksi (khusus Kalman)."""
        self.miss += 1
        if self.kf is not None:
            cx, cy = float(self.kf.statePre[0, 0]), float(self.kf.statePre[1, 0])
            x, y, w, h = self.box
            self.box = (int(cx - w / 2), int(cy - h / 2), w, h)


class Tracker:
    def __init__(self, kind="Centroid"):
        self.kind = kind
        self.kalman = kind == "Kalman"
        self.tracks = []
        self.next_id = 1

    def step(self, boxes, frame_idx):
        preds = [t.predict() for t in self.tracks]
        pairs = self._match(preds, boxes)
        used_t, used_d = set(), set()
        for ti, di in pairs:
            self.tracks[ti].update(boxes[di])
            used_t.add(ti)
            used_d.add(di)
        for i, t in enumerate(self.tracks):
            if i not in used_t:
                t.coast()
        self.tracks = [t for t in self.tracks if t.miss <= C.MAX_MISSING]
        for di, b in enumerate(boxes):
            if di not in used_d:
                self.tracks.append(Track(self.next_id, b, frame_idx, self.kalman))
                self.next_id += 1
        # yang dilaporkan: track yang sedang terlihat, atau sedang diprediksi (Kalman)
        out = []
        for t in self.tracks:
            if t.miss == 0 or (self.kalman and t.age > 5 and t.miss <= 10):
                out.append((t.id, t.box, t.miss > 0))
        return out

    def _match(self, preds, boxes):
        if not preds or not boxes:
            return []
        cost = np.zeros((len(preds), len(boxes)))
        for i, p in enumerate(preds):
            for j, b in enumerate(boxes):
                c = centroid(b)
                cost[i, j] = np.hypot(p[0] - c[0], p[1] - c[1])
        if self.kalman:
            rows, cols = linear_sum_assignment(cost)
            return [(r, c) for r, c in zip(rows, cols) if cost[r, c] < C.MAX_JUMP]
        # greedy: pasangan termurah dulu
        pairs, ut, ud = [], set(), set()
        for idx in np.argsort(cost, axis=None):
            r, c = divmod(int(idx), len(boxes))
            if r in ut or c in ud or cost[r, c] >= C.MAX_JUMP:
                continue
            pairs.append((r, c))
            ut.add(r)
            ud.add(c)
        return pairs


TRACKERS = ("Centroid", "Kalman")
