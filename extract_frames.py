"""
Save every Nth frame of a video as images, so you can pick NORMAL frames
and add them to data/train/normal.

Usage:
  python extract_frames.py --video "path\to\video.mp4" --out frames_wood --every 60
Optional: --roi x,y,w,h  (same crop you use in the video command), --max 200,
          --start 2388 --end 2470  (only frames in that range)
"""
import argparse
import os

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--out", default="frames")
ap.add_argument("--every", type=int, default=60, help="save 1 frame every N frames")
ap.add_argument("--roi", default=None, help="x,y,w,h")
ap.add_argument("--max", type=int, default=300)
ap.add_argument("--start", type=int, default=0, help="first video frame number to save")
ap.add_argument("--end", type=int, default=10**9, help="last video frame number to save")
a = ap.parse_args()

cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    raise SystemExit(f"Cannot open video: {a.video}")
roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
os.makedirs(a.out, exist_ok=True)
i = saved = 0
while saved < a.max:
    ok, fr = cap.read()
    if not ok:
        break
    if i > a.end:
        break
    if i >= a.start and (i - a.start) % a.every == 0:
        if roi:
            x, y, w, h = roi
            fr = fr[y:y + h, x:x + w]
        cv2.imwrite(os.path.join(a.out, f"frame_{i:06d}.jpg"), fr)
        saved += 1
    i += 1
cap.release()
print(f"Saved {saved} frames to {a.out} (video had {i} frames read)")
