"""Dua detektor gerakan: frame differencing (3 frame) dan MOG2.

Keduanya mengembalikan mask biner. Bounding box diambil dari mask yang sama
lewat `boxes_from_mask`, jadi perbedaan hasil murni datang dari detektornya.
"""
from collections import deque

import cv2
import numpy as np

import config as C

_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_TALL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 21))


def _prep(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(g, (5, 5), 0)


class FrameDiff:
    """Selisih tiga frame: |f(t)-f(t-k)| AND |f(t+k)-f(t)| versi kausal.

    Video 60 fps bergerak sangat sedikit per frame, jadi jaraknya k=3 frame.
    Mask dari dua selisih digabung OR agar badan yang bergerak lambat tidak bolong.
    """
    name = "FrameDiff"

    def __init__(self, gap=3, thresh=C.DIFF_THRESH):
        self.buf = deque(maxlen=2 * gap + 1)
        self.gap = gap
        self.thresh = thresh

    def apply(self, frame):
        g = _prep(frame)
        self.buf.append(g)
        if len(self.buf) < self.buf.maxlen:
            return np.zeros_like(g)
        a, b, c = self.buf[0], self.buf[self.gap], self.buf[-1]
        d1 = cv2.absdiff(b, a)
        d2 = cv2.absdiff(c, b)
        # normalisasi kecerahan global supaya lampu padam tidak jadi satu blob raksasa
        shift = abs(float(np.median(c)) - float(np.median(a)))
        t = self.thresh + 0.8 * shift
        m = cv2.bitwise_or(cv2.threshold(d1, t, 255, cv2.THRESH_BINARY)[1],
                           cv2.threshold(d2, t, 255, cv2.THRESH_BINARY)[1])
        return clean(m)


class MOG2:
    name = "MOG2"

    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=C.MOG2_HISTORY, varThreshold=C.MOG2_VAR, detectShadows=True)
        self.prev_med = None

    def apply(self, frame):
        g = cv2.GaussianBlur(frame, (5, 5), 0)
        med = float(np.median(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)))
        # kalau kecerahan loncat drastis (lampu), model dipaksa belajar cepat
        lr = -1
        if self.prev_med is not None and abs(med - self.prev_med) > 12:
            lr = 0.5
        self.prev_med = med
        m = self.bg.apply(g, learningRate=lr)
        m = cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1]  # buang bayangan (127)
        return clean(m)


def clean(mask):
    m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _K9)
    m = cv2.dilate(m, _TALL)  # sambung kepala-badan-kaki yang sering terpisah
    return m


def boxes_from_mask(mask, min_area=C.MIN_BLOB):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= min_area]
    return merge_boxes(boxes)


def merge_boxes(boxes, gap=8):
    """Gabungkan kotak yang saling tumpang tindih / hampir menempel."""
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        out = []
        while boxes:
            x, y, w, h = boxes.pop()
            i = 0
            while i < len(boxes):
                X, Y, W, H = boxes[i]
                if x - gap < X + W and X - gap < x + w and y - gap < Y + H and Y - gap < y + h:
                    nx, ny = min(x, X), min(y, Y)
                    w, h = max(x + w, X + W) - nx, max(y + h, Y + H) - ny
                    x, y = nx, ny
                    boxes.pop(i)
                    changed = True
                else:
                    i += 1
            out.append((x, y, w, h))
        boxes = out
    return boxes


DETECTORS = {"FrameDiff": FrameDiff, "MOG2": MOG2}
