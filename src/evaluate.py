"""Hitung metrik dari hasil deteksi/tracking terhadap ground truth."""
import csv
import os
from collections import defaultdict

import numpy as np

import config as C

IOU_MIN = 0.3


def load_gt(name):
    by_f = defaultdict(list)
    with open(os.path.join(C.ANNOT, name + ".csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            by_f[int(r["frame"])].append(tuple(int(r[k]) for k in "xywh"))
    return by_f


def load_falls():
    out = {}
    with open(os.path.join(C.ANNOT, "jatuh.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            out[r["video"]] = (int(r["mulai"]), int(r["menyentuh_lantai"]), int(r["bangun"]))
    return out


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def match(gts, dets):
    """Greedy IoU. Return list (gi, di, iou)."""
    cand = sorted(((iou(g, d), gi, di) for gi, g in enumerate(gts) for di, d in enumerate(dets)),
                  reverse=True)
    used_g, used_d, out = set(), set(), []
    for v, gi, di in cand:
        if v < IOU_MIN or gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        out.append((gi, di, v))
    return out


def link_gt(gt, n_frames, max_jump=120):
    """Beri ID tetap pada kotak GT (nearest centroid antar frame) supaya ID switch bisa dihitung."""
    ids = {}
    prev = []   # (gid, cx, cy)
    nxt = 0
    for f in range(n_frames):
        cur = []
        boxes = gt.get(f, [])
        free = list(range(len(boxes)))
        for gid, px, py in prev:
            best, bj = max_jump, None
            for j in free:
                x, y, w, h = boxes[j]
                d = np.hypot(x + w / 2 - px, y + h / 2 - py)
                if d < best:
                    best, bj = d, j
            if bj is not None:
                free.remove(bj)
                ids[(f, bj)] = gid
                x, y, w, h = boxes[bj]
                cur.append((gid, x + w / 2, y + h / 2))
        for j in free:
            ids[(f, j)] = nxt
            x, y, w, h = boxes[j]
            cur.append((nxt, x + w / 2, y + h / 2))
            nxt += 1
        prev = cur
    return ids


def speed_series(points, fps, step=6):
    """points: {frame: (cx,cy)} -> {frame: px/s} pakai selisih `step` frame."""
    out = {}
    for f, (x, y) in points.items():
        p = points.get(f - step)
        if p is not None:
            out[f] = np.hypot(x - p[0], y - p[1]) * fps / step
    return out


def detection_metrics(gt, det_boxes, n_frames):
    tp = fp = fn = 0
    ious = []
    for f in range(n_frames):
        g, d = gt.get(f, []), det_boxes[f]
        m = match(g, d)
        tp += len(m)
        fp += len(d) - len(m)
        fn += len(g) - len(m)
        ious += [v for *_, v in m]
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(TP=tp, FP=fp, FN=fn, precision=p, recall=r, f1=f1,
                mean_iou=float(np.mean(ious)) if ious else 0.0)


def tracking_metrics(gt, tracks_by_f, n_frames, fps):
    gid = link_gt(gt, n_frames)
    errs, last_tid = [], {}
    switches = 0
    gt_pts, trk_pts = defaultdict(dict), defaultdict(dict)
    covered = total = 0
    for f in range(n_frames):
        g = gt.get(f, [])
        trs = tracks_by_f.get(f, [])
        total += len(g)
        m = match(g, [b for _, b, _ in trs])
        for gi, ti, _ in m:
            gx, gy, gw, gh = g[gi]
            tid, (x, y, w, h), _ = trs[ti]
            errs.append(np.hypot(x + w / 2 - gx - gw / 2, y + h / 2 - gy - gh / 2))
            k = gid[(f, gi)]
            if k in last_tid and last_tid[k] != tid:
                switches += 1
            last_tid[k] = tid
            covered += 1
            gt_pts[k][f] = (gx + gw / 2, gy + gh / 2)
            trk_pts[k][f] = (x + w / 2, y + h / 2)
    sp_err = []
    for k in gt_pts:
        sg, st = speed_series(gt_pts[k], fps), speed_series(trk_pts[k], fps)
        sp_err += [abs(sg[f] - st[f]) for f in sg if f in st]
    n_ids = len({tid for f in tracks_by_f for tid, _, _ in tracks_by_f[f]})
    return dict(position_error=float(np.mean(errs)) if errs else float("nan"),
                track_coverage=covered / total if total else 0.0,
                id_switches=switches, n_track_ids=n_ids,
                speed_error=float(np.mean(sp_err)) if sp_err else float("nan"))


def lying_recall(gt, det_boxes, span):
    """Recall deteksi khusus saat korban terbaring diam (menyentuh_lantai .. bangun)."""
    _, f0, f1 = span
    hit = tot = 0
    for f in range(f0, f1):
        g = gt.get(f, [])
        tot += len(g)
        hit += len(match(g, det_boxes[f])) if f < len(det_boxes) else 0
    return hit / tot if tot else float("nan")


def fall_metrics(events, span, fps):
    """events: list frame kejadian jatuh. span: (mulai, menyentuh, bangun) atau None."""
    if span is None:
        return dict(fall_tp=0, fall_fp=len(events), fall_fn=0, fall_delay_s=float("nan"))
    start, touch, _ = span
    ok = [f for f in events if start - fps // 2 <= f <= touch + 2 * fps]
    tp = 1 if ok else 0
    return dict(fall_tp=tp, fall_fp=len(events) - len(ok), fall_fn=1 - tp,
                fall_delay_s=(min(ok) - touch) / fps if ok else float("nan"))
