# Few-Shot Defect Inspection (PatchCore-style)

Detect defects on a conveyor belt using only a handful of **normal** images for training. No defect images are needed for training. The model learns what "normal" looks like and flags anything that looks different, with a heatmap showing where.

Works on a folder of images, a video file, or a live camera.

## How it works

1. A frozen pretrained ResNet18 turns each image into patch features (layer2 + layer3).
2. Patch features of the few normal training images are stored in a memory bank.
3. For a new image, each patch is compared with its nearest neighbour in the bank. The largest distance is the image's anomaly score.
4. Score above the threshold means DEFECT. The patch score map is shown as a heatmap.
5. In live/video mode the decision is smoothed over the last 5 frames to avoid flicker.

This is a simplified PatchCore-style implementation (no coreset subsampling, random subsampling only if the bank is very large). Reference idea: *Towards Total Recall in Industrial Anomaly Detection* (PatchCore, Roth et al., 2022).

## Data

Experiments use the public dataset **"In-lab Image Dataset of Foreign Objects and Anomalies in Iron Ore Conveyor Belts"** (Mendeley Data): https://data.mendeley.com/datasets/s25x2bnshz/1
Please check the licence and citation instructions on that page. The dataset is **not** included in this repository.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+ recommended. A GPU is optional (everything below was run on CPU).

## Usage

Make a small train/test set from the big dataset (no need to unzip everything):

```bash
python prepare_subset.py --folder image-data --out data --train-n 10 --test-n 200
# or: python prepare_subset.py --zip image-data.zip --out data --train-n 10 --test-n 200
```

Train, evaluate, run:

```bash
python defect_inspector.py train    --train-dir data/train/normal --out model.pt
python defect_inspector.py evaluate --model model.pt --test-dir data/test
python defect_inspector.py evaluate --model model.pt --test-dir data/test --save-best-threshold
python defect_inspector.py predict  --model model.pt --image some.jpg
python defect_inspector.py replay   --model model.pt --folder data/test --fps 5
python defect_inspector.py video    --model model.pt --source video.mp4 --roi 0,0,1280,640 --skip 2
python defect_inspector.py live     --model model.pt --camera 0
```

Window keys (video / live / replay): `q` quit, `s` save frame, `h` heatmap on/off, `c` recalibrate threshold (show about 30 good frames), `+` / `-` change threshold.

`extract_frames.py` saves frames from a video so you can pick normal ones to add to the training folder.

## Results

Setup: 10 normal training frames. Test set: 200 normal + 200 anomalous frames from the dataset's own test split. CPU only.

| Model | AUROC | Accuracy | Recall | Precision | F1 | Speed (evaluate) |
|---|---|---|---|---|---|---|
| `model.pt` (10 images, flip augmentation) | 0.9853 | 0.9375 | 0.9550 | 0.9227 | 0.9386 | 12.3 img/s |
| `model_fast.pt` (10 images, no augmentation) | 0.9809 | 0.9300 | 0.9350 | 0.9257 | 0.9303 | 28.2 img/s |
| `model_v2.pt` (+15 normal frames from the wood video) | 0.9872 | 0.9375 | 0.9600 | 0.9187 | 0.9389 | n/a |

### Real-video check (foreign object: wood log)

| Model | Video | Frames scored | DEFECT |
|---|---|---|---|
| `model_fast.pt` | wood | about 7,500 | about 78% |
| `model_v2.pt` | wood | 1,949 | 8.3% |
| `model_v2.pt` | wood_2 | 2,068 | 6.5% |
| `model_v2.pt` | wood_3 | 1,706 | 8.9% |

In `wood_3`, the DEFECT frames form 3 long clusters (video frames about 2388-2470, 2722-2778, 2952-3016). Manual inspection of sampled frames from all 3 clusters showed the wood log.

## Limitations (please read)

- The decision threshold was **tuned on the same test set** used to report accuracy, so the accuracy numbers are optimistic. AUROC does not depend on the threshold.
- The test frames come from the same recordings as the training frames. Results on a different camera, belt or lighting will differ.
- The first model produced many false alarms on a different video (about 78% DEFECT), because the scene was not covered by the 10 training images. Adding a few normal frames from that video cut this to 6-9%. In practice, train on normal images from the camera you will deploy with.
- The real-video check measures how often DEFECT is raised, not accuracy: there are no frame-level labels for those videos. Only 3 clusters were checked by eye, and the isolated single-frame DEFECT detections were not checked.
- Frame rates depend heavily on `--skip` and the display delay. Use the `evaluate` speed (images/sec) for model speed.

## Files

| File | Purpose |
|---|---|
| `defect_inspector.py` | Train, evaluate, predict, replay, video and live modes |
| `prepare_subset.py` | Builds a small train/test folder from the big dataset |
| `extract_frames.py` | Saves frames from a video |
| `requirements.txt` | Python dependencies |
