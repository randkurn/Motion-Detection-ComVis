"""Baca dan tulis video.

OpenCV menulis mp4v. Kalau paket imageio-ffmpeg terpasang, hasilnya diubah ke
H.264 supaya bisa diputar langsung di browser/GitHub dan ukurannya lebih kecil.
"""
import os
import subprocess

import cv2

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = None


def read_frames(path, size=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, size, interpolation=cv2.INTER_AREA) if size else f)
    cap.release()
    return frames


def fps_of(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps


class Writer:
    def __init__(self, path, fps, size):
        self.vw = None
        self.final = path
        self.path = path + ".tmp.mp4" if FFMPEG else path
        for code in ("mp4v", "XVID"):
            vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*code), fps, size)
            if vw.isOpened():
                self.vw = vw
                break
        if self.vw is None:
            raise RuntimeError("tidak bisa menulis " + path)
        self.size = size

    def write(self, frame):
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.vw.write(frame)

    def close(self):
        self.vw.release()
        if self.path != self.final:
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", self.path,
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "27",
                            "-preset", "medium", "-movflags", "+faststart", self.final], check=True)
            os.remove(self.path)
