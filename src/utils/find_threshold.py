import json
import os
import sys
import numpy as np
import torch

from torch.utils.data import DataLoader
from src.dataset import SkeletonSequenceDataset
from src.models.partial_autoregressive import PartialAutoregressiveFC
from src.training import SeeKerTrainer

N = 3  # frames in a row above the threshold to raise an alarm

ckpt_path = sys.argv[1]
ckpt = torch.load(ckpt_path, weights_only=False)
args = ckpt["args"]
seg_len = args.seg_len

in_dim = 2 * 18 * seg_len
model = PartialAutoregressiveFC(dim=in_dim, hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
                                droppout=args.droppout)
model.load_state_dict(ckpt["state_dict"])
model.to(args.device).eval()
trainer = SeeKerTrainer.__new__(SeeKerTrainer)
trainer.model = model

ds = SkeletonSequenceDataset(args.pose_path["validate"], seg_len=seg_len, dataset=args.dataset)

losses = []
with torch.no_grad():
    for data_arr in DataLoader(ds, batch_size=1024):
        x = torch.permute(data_arr[0], (0, 2, 3, 1))[..., :2].to(args.device).float()
        losses.append(-trainer.joint_lnp(x).sum(-1).cpu())
losses = torch.cat(losses).numpy()

def alarm_frames(scores, threshold, N):
    alarms = []
    run = 0

    for frame in range(max(scores) + 1):
        if frame in scores and scores[frame] > threshold:
            run += 1
        else:
            run = 0
        if run == N:
            alarms.append(frame)
    return alarms

def total_alarms(threshold):
    return sum(len(alarm_frames(scores, threshold, N)) for scores in clip_scores.values())

# Builds clip_scores dict with keys for each clip (Calibration1, Calibration2, etc)
# Values being a dict of frame to scores
clip_scores = {}
for i in range(len(losses)):
    clip = ds.segs_meta[i][1]
    frame = int(ds.segs_meta[i][3]) + seg_len - 1

    if clip not in clip_scores:
        clip_scores[clip] = {}

    clip_scores[clip][frame] = losses[i]

lo = losses.min()
hi = losses.max()

for _ in range(30):
    mid = (lo + hi) / 2
    if total_alarms(mid) == 0:
        hi = mid
    else:
        lo = mid

threshold = hi

print(f"threshold = {threshold:.1f}, N = {N}")
print(f"From:")

for clip, scores in clip_scores.items():
    for frame in alarm_frames(scores, lo, N):
        print(f"  {clip} frame {frame} ({frame // 1800}:{frame / 30 % 60:04.1f})")