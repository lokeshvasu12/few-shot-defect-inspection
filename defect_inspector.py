#!/usr/bin/env python3
"""
Few-shot defect inspection (PatchCore-style anomaly detection)
==============================================================
Train on only a FEW normal images (5-10). No defect images needed.
Anything that looks different from "normal" gets a high anomaly score.

Folder layout expected (made by prepare_subset.py):
    data/train/normal/       few normal images (training)
    data/test/normal/        normal images (testing)
    data/test/anomalous/     defective images (testing)

Commands:
    python defect_inspector.py train    --train-dir data/train/normal --out model.pt
    python defect_inspector.py evaluate --model model.pt --test-dir data/test
    python defect_inspector.py predict  --model model.pt --image some.jpg
    python defect_inspector.py replay   --model model.pt --folder data/test --fps 5
    python defect_inspector.py video    --model model.pt --source video.mp4
    python defect_inspector.py live     --model model.pt --camera 0

Keys in live / video / replay window:
    q quit | s save frame | h heatmap on/off | c recalibrate threshold
    (show ~30 GOOD frames) | + / - raise / lower threshold
"""
import argparse
import csv
import os
import random
import sys
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def seed_all(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def list_images(folder: str) -> list:
    """Return all image paths under folder (recursive, sorted)."""
    if not os.path.isdir(folder):
        raise SystemExit(f"Folder not found: {folder}")
    out = []
    for dp, _, fs in os.walk(folder):
        for f in fs:
            if f.lower().endswith(IMG_EXT):
                out.append(os.path.join(dp, f))
    out.sort()
    if not out:
        raise SystemExit(f"No images found in: {folder}")
    return out


def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def batched(items, n):
    for i in range(0, len(items), n):
        yield items[i:i + n]


# --------------------------------------------------------------------------
# feature extractor (frozen pretrained CNN, layer2 + layer3 patch features)
# --------------------------------------------------------------------------
class Extractor:
    def __init__(self, backbone: str = "resnet18", size: int = 224, dim: int = 384):
        self.size, self.dim = size, dim
        try:
            if backbone == "resnet18":
                net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            elif backbone == "wide_resnet50_2":
                net = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.DEFAULT)
            else:
                raise SystemExit(f"Unknown backbone: {backbone}")
        except Exception as e:  # most common: no internet on first run
            raise SystemExit(f"Could not load pretrained weights ({e}). "
                             "Connect to the internet for the first run.")
        self.net = net.eval().to(DEV)

    @torch.no_grad()
    def features(self, rgb_list):
        """rgb_list: list of HxWx3 uint8 RGB images -> (B, h*w, dim), (h, w)."""
        x = np.stack([cv2.resize(i, (self.size, self.size)) for i in rgb_list])
        x = (x.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x).permute(0, 3, 1, 2).to(DEV)
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer1(x)
        f2 = n.layer2(x)
        f3 = n.layer3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1)          # local neighbourhood aggregation
        f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([f2, f3], dim=1)           # B, C, h, w
        b, c, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(b * h * w, 1, c)
        f = F.adaptive_avg_pool1d(f, self.dim).squeeze(1)
        return f.reshape(b, h * w, self.dim), (h, w)


def nn_distance(q: torch.Tensor, bank: torch.Tensor, chunk: int = 20000) -> torch.Tensor:
    """Distance from each query patch to its nearest patch in the memory bank."""
    best = None
    for i in range(0, bank.shape[0], chunk):
        d = torch.cdist(q, bank[i:i + chunk]).min(dim=1).values
        best = d if best is None else torch.minimum(best, d)
    return best


# --------------------------------------------------------------------------
# model = memory bank of normal patches + threshold
# --------------------------------------------------------------------------
class Inspector:
    def __init__(self, bank, backbone, size, dim, threshold):
        self.bank = bank.to(DEV)
        self.backbone, self.size, self.dim = backbone, size, dim
        self.threshold = float(threshold)
        self.ext = Extractor(backbone, size, dim)

    @classmethod
    def load(cls, path: str):
        if not os.path.isfile(path):
            raise SystemExit(f"Model file not found: {path} (run the train command first)")
        d = torch.load(path, map_location="cpu")
        return cls(d["bank"], d["backbone"], d["size"], d["dim"], d["threshold"])

    def save(self, path: str, extra=None):
        d = {"bank": self.bank.cpu(), "backbone": self.backbone, "size": self.size,
             "dim": self.dim, "threshold": self.threshold}
        if extra:
            d.update(extra)
        torch.save(d, path)

    @torch.no_grad()
    def score(self, rgbs):
        """Return list of (image_score, patch_score_map) for each image."""
        f, (h, w) = self.ext.features(rgbs)
        out = []
        for b in range(f.shape[0]):
            d = nn_distance(f[b], self.bank)
            m = d.reshape(h, w).float().cpu().numpy()
            out.append((float(m.max()), m))
        return out


def heat_overlay(rgb, m, thr, alpha=0.45):
    """Blend the anomaly map on the image. Colour scale is tied to the threshold."""
    h, w = rgb.shape[:2]
    up = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    up = cv2.GaussianBlur(up, (0, 0), sigmaX=max(2.0, w / 64))
    norm = np.clip(up / (2 * thr), 0, 1)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(bgr, 1 - alpha, heat, alpha, 0)


def draw_status(bgr, defect, score, thr, fps=None, extra=""):
    color = (0, 0, 220) if defect else (0, 150, 0)
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 48), color, -1)
    cv2.putText(bgr, "DEFECT" if defect else "OK", (10, 35), FONT, 1.1, (255, 255, 255), 3)
    info = f"score {score:.2f} | thr {thr:.2f}"
    if fps:
        info += f" | {fps:.1f} FPS"
    if extra:
        info += f" | {extra}"
    y = bgr.shape[0] - 10
    cv2.putText(bgr, info, (10, y), FONT, 0.55, (0, 0, 0), 4)
    cv2.putText(bgr, info, (10, y), FONT, 0.55, (255, 255, 255), 1)
    return bgr


# --------------------------------------------------------------------------
# TRAIN
# --------------------------------------------------------------------------
def cmd_train(a):
    seed_all(0)
    paths = list_images(a.train_dir)
    print(f"Device: {DEV} | training images: {len(paths)}")
    if len(paths) > 50:
        print("Note: few-shot means 5-10 images; using more is fine but slower.")
    ext = Extractor(a.backbone, a.size, a.dim)

    per_image = []          # list of (views*hw, D) tensors; first hw rows = original view
    hw = None
    for i, p in enumerate(paths, 1):
        img = load_rgb(p)
        views = [img]
        if a.augment:       # flips give extra normal variety from very few images
            views += [np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(img[::-1])]
        f, (h, w) = ext.features(views)
        hw = h * w
        per_image.append(f.reshape(-1, a.dim))
        print(f"  features {i}/{len(paths)}", end="\r")
    print()

    bank = torch.cat(per_image)
    print(f"Memory bank: {bank.shape[0]} patches x {bank.shape[1]} dims")
    if bank.shape[0] > a.max_bank:
        idx = torch.randperm(bank.shape[0])[:a.max_bank]
        bank = bank[idx]
        print(f"Subsampled bank to {bank.shape[0]} patches")

    # Threshold: leave-one-out scores on the training images
    loo = []
    if len(paths) >= 3:
        for i in range(len(paths)):
            others = torch.cat([per_image[j] for j in range(len(paths)) if j != i])
            q = per_image[i][:hw]
            loo.append(float(nn_distance(q, others).max()))
        mean, std = float(np.mean(loo)), float(np.std(loo))
        thr = max(mean + a.k * std, max(loo))
        print(f"Leave-one-out scores: mean {mean:.3f}, std {std:.3f}")
    else:
        q = per_image[0][:hw]
        thr = float(nn_distance(q, bank).max()) * 1.5 + 1e-6
        print("Fewer than 3 images: using a rough threshold. Add more normal images.")
    print(f"Threshold = {thr:.3f}  (tune later with evaluate --save-best-threshold)")

    insp = Inspector.__new__(Inspector)
    insp.bank, insp.backbone, insp.size, insp.dim = bank, a.backbone, a.size, a.dim
    insp.threshold, insp.ext = thr, ext
    insp.save(a.out, extra={"loo_scores": loo})
    print(f"Saved model -> {a.out}")


# --------------------------------------------------------------------------
# EVALUATE
# --------------------------------------------------------------------------
def cmd_evaluate(a):
    from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                                 roc_auc_score, roc_curve)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    insp = Inspector.load(a.model)
    normal = list_images(os.path.join(a.test_dir, "normal"))
    anomal = list_images(os.path.join(a.test_dir, "anomalous"))
    paths = normal + anomal
    y = np.array([0] * len(normal) + [1] * len(anomal))
    print(f"Device: {DEV} | test normal: {len(normal)} | test anomalous: {len(anomal)}")

    scores, maps = [], []
    t0 = time.time()
    for bi, chunk in enumerate(batched(paths, a.batch)):
        res = insp.score([load_rgb(p) for p in chunk])
        scores += [r[0] for r in res]
        maps += [r[1] for r in res]
        print(f"  scored {min((bi + 1) * a.batch, len(paths))}/{len(paths)}", end="\r")
    print(f"\nSpeed: {len(paths) / (time.time() - t0):.1f} images/sec")
    s = np.array(scores)

    thr = a.threshold if a.threshold else insp.threshold
    pred = (s >= thr).astype(int)
    auc = roc_auc_score(y, s)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    acc = float((pred == y).mean())
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print("\n=== RESULTS ===")
    print(f"Image AUROC : {auc:.4f}   (threshold-free quality; 1.0 is perfect)")
    print(f"Threshold   : {thr:.3f}")
    print(f"Accuracy    : {acc:.4f}   Precision: {p:.4f}   Recall: {r:.4f}   F1: {f1:.4f}")
    print("Confusion matrix (rows=true, cols=pred)  [normal, anomalous]")
    print(cm)

    # best-F1 threshold on this test set (slightly optimistic; use a separate set to be strict)
    best_t, best_f1 = thr, -1.0
    for t in np.unique(s):
        pf = precision_recall_fscore_support(y, (s >= t).astype(int), average="binary",
                                             zero_division=0)[2]
        if pf > best_f1:
            best_f1, best_t = pf, float(t)
    print(f"Best-F1 threshold on this set: {best_t:.3f} (F1 {best_f1:.4f})")
    if a.save_best_threshold:
        insp.threshold = best_t
        insp.save(a.model)
        print(f"Saved new threshold into {a.model}")

    os.makedirs(a.out_dir, exist_ok=True)
    fpr, tpr, _ = roc_curve(y, s)
    plt.figure(figsize=(4.5, 4.5))
    plt.plot(fpr, tpr, label=f"AUROC {auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "roc.png"), dpi=120)
    plt.close()
    plt.figure(figsize=(6, 4))
    plt.hist(s[y == 0], bins=30, alpha=0.7, label="normal")
    plt.hist(s[y == 1], bins=30, alpha=0.7, label="anomalous")
    plt.axvline(thr, color="k", ls="--", label="threshold")
    plt.xlabel("Anomaly score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(a.out_dir, "hist.png"), dpi=120)
    plt.close()

    ex_dir = os.path.join(a.out_dir, "examples")
    os.makedirs(ex_dir, exist_ok=True)
    right = [i for i in range(len(paths)) if y[i] == 1 and pred[i] == 1][:5]
    wrong = [i for i in range(len(paths)) if y[i] != pred[i]][:5]
    for tag, ids in (("correct", right), ("wrong", wrong)):
        for i in ids:
            rgb = load_rgb(paths[i])
            view = heat_overlay(rgb, maps[i], thr)
            view = draw_status(view, pred[i] == 1, s[i], thr,
                               extra="truth: " + ("anomalous" if y[i] else "normal"))
            cv2.imwrite(os.path.join(ex_dir, f"{tag}_{i:04d}.png"), view)
    print(f"Saved roc.png, hist.png and examples/ in {a.out_dir}/")


# --------------------------------------------------------------------------
# PREDICT (single image)
# --------------------------------------------------------------------------
def cmd_predict(a):
    insp = Inspector.load(a.model)
    thr = a.threshold if a.threshold else insp.threshold
    rgb = load_rgb(a.image)
    score, m = insp.score([rgb])[0]
    defect = score >= thr
    print(f"{'DEFECT' if defect else 'OK'}  score={score:.3f}  threshold={thr:.3f}")
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "pred.png")
    cv2.imwrite(out, draw_status(heat_overlay(rgb, m, thr), defect, score, thr))
    print(f"Saved overlay -> {out}")


# --------------------------------------------------------------------------
# LIVE / VIDEO / REPLAY
# --------------------------------------------------------------------------
def frames_camera(idx):
    cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {idx}. Try --camera 1, close other apps "
                         "using the camera, or check permissions.")
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                print("Camera read failed, stopping.")
                break
            yield fr, None
    finally:
        cap.release()


def frames_video(path):
    if not os.path.isfile(path):
        raise SystemExit(f"Video not found: {path}")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {path}")
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                print("End of video.")
                break
            yield fr, None
    finally:
        cap.release()


def frames_replay(folder, seed=0):
    paths = list_images(folder)
    random.Random(seed).shuffle(paths)
    for p in paths:
        fr = cv2.imread(p)
        if fr is None:
            continue
        truth = "anomalous" if "anomal" in p.lower() else "normal"
        yield fr, truth


def run_stream(insp, gen, a, delay_ms):
    thr = a.threshold if a.threshold else insp.threshold
    roi = None
    if a.roi:
        try:
            roi = tuple(int(v) for v in a.roi.split(","))
            assert len(roi) == 4
        except Exception:
            raise SystemExit("--roi must look like x,y,w,h  (example: --roi 100,50,400,300)")
    os.makedirs(a.out_dir, exist_ok=True)
    # one log file per run, so different runs never get mixed together
    log_path = os.path.join(a.out_dir, f"log_{datetime.now():%Y%m%d_%H%M%S}.csv")
    logf = open(log_path, "w", newline="")
    wr = csv.writer(logf)
    wr.writerow(["frame", "timestamp", "score", "label", "threshold"])
    n_scored, n_defect = 0, 0

    hist = deque(maxlen=5)
    show_heat, calib = True, None
    last, n, fps, t_prev = None, 0, None, time.time()
    win = "Defect Inspector (q quit, s save, h heatmap, c calibrate, +/- threshold)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        for frame, truth in gen:
            if roi:
                x, y, w, h = roi
                frame = frame[y:y + h, x:x + w]
                if frame.size == 0:
                    raise SystemExit("ROI is outside the frame. Check --roi values.")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            if last is None or n % a.skip == 0:
                score, m = insp.score([rgb])[0]
                last = (score, m)
                hist.append(score >= thr)
                if calib is not None:
                    calib.append(score)
                    if len(calib) >= 30:
                        thr = max(float(np.mean(calib) + 3 * np.std(calib)),
                                  float(max(calib)) * 1.05)
                        print(f"New threshold from good frames: {thr:.3f}")
                        calib = None
                n_scored += 1
                n_defect += int(score >= thr)
                wr.writerow([n, datetime.now().isoformat(timespec="seconds"),
                             f"{score:.4f}", "DEFECT" if score >= thr else "OK", f"{thr:.3f}"])
            n += 1
            score, m = last
            defect = sum(hist) * 2 > len(hist)      # majority of last 5 -> no flicker

            view = heat_overlay(rgb, m, thr) if show_heat else frame.copy()
            now = time.time()
            inst = 1.0 / max(now - t_prev, 1e-6)
            fps = inst if fps is None else 0.9 * fps + 0.1 * inst
            t_prev = now
            extra = f"truth: {truth}" if truth else ""
            if calib is not None:
                extra = f"CALIBRATING {len(calib)}/30"
            view = draw_status(view, defect, score, thr, fps, extra)
            cv2.imshow(win, view)

            k = cv2.waitKey(delay_ms) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("s"):
                fn = os.path.join(a.out_dir, f"frame_{datetime.now():%H%M%S}.png")
                cv2.imwrite(fn, view)
                print("Saved", fn)
            elif k == ord("h"):
                show_heat = not show_heat
            elif k == ord("c"):
                calib = []
                print("Calibrating: show ~30 GOOD frames now...")
            elif k in (ord("+"), ord("=")):
                thr *= 1.05
            elif k in (ord("-"), ord("_")):
                thr *= 0.95
            if n % 50 == 0:
                logf.flush()
    finally:
        logf.close()
        cv2.destroyAllWindows()
    if fps:
        print(f"Average speed at the end: {fps:.1f} FPS")
    if n_scored:
        print(f"Frames scored: {n_scored} | DEFECT: {n_defect} ({100.0 * n_defect / n_scored:.1f}%)")
        print(f"Log saved: {log_path}")


def cmd_live(a):
    run_stream(Inspector.load(a.model), frames_camera(a.camera), a, 1)


def cmd_video(a):
    run_stream(Inspector.load(a.model), frames_video(a.source), a, 1)


def cmd_replay(a):
    delay = max(1, int(1000 / a.fps))
    run_stream(Inspector.load(a.model), frames_replay(a.folder), a, delay)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="Few-shot defect inspection (PatchCore-style)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--model", default="model.pt")
        p.add_argument("--threshold", type=float, default=None, help="override saved threshold")
        p.add_argument("--out-dir", default="results")

    def stream(p):
        common(p)
        p.add_argument("--roi", default=None, help="x,y,w,h crop of the product area")
        p.add_argument("--skip", type=int, default=1, help="process every Nth frame")

    t = sub.add_parser("train")
    t.add_argument("--train-dir", required=True)
    t.add_argument("--out", default="model.pt")
    t.add_argument("--backbone", choices=["resnet18", "wide_resnet50_2"], default="resnet18")
    t.add_argument("--size", type=int, default=224)
    t.add_argument("--dim", type=int, default=384)
    t.add_argument("--k", type=float, default=3.0, help="threshold = mean + k*std (leave-one-out)")
    t.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--max-bank", type=int, default=60000)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate")
    common(e)
    e.add_argument("--test-dir", required=True)
    e.add_argument("--batch", type=int, default=16)
    e.add_argument("--save-best-threshold", action="store_true")
    e.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("predict")
    common(p)
    p.add_argument("--image", required=True)
    p.set_defaults(fn=cmd_predict)

    l = sub.add_parser("live")
    stream(l)
    l.add_argument("--camera", type=int, default=0)
    l.set_defaults(fn=cmd_live)

    v = sub.add_parser("video")
    stream(v)
    v.add_argument("--source", required=True)
    v.set_defaults(fn=cmd_video)

    r = sub.add_parser("replay")
    stream(r)
    r.add_argument("--folder", required=True)
    r.add_argument("--fps", type=float, default=5)
    r.set_defaults(fn=cmd_replay)
    return ap


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.fn(args)
