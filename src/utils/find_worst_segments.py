"""
Helper script to list the moments a checkpoint finds most surprising in a split, with the
video timestamp of each and a check of the pose data at that moment.

Usage:
    python -m src.find_worst_segments exp_dir/workspace/<timestamp>/checkpoint_best.pth validation [top_n]
"""

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import SkeletonSequenceDataset
from src.models.partial_autoregressive import PartialAutoregressiveFC
from src.training import SeeKerTrainer

FPS = 30

ckpt_path, split = sys.argv[1], sys.argv[2]
top_n = int(sys.argv[3]) if len(sys.argv) > 3 else 15

ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
args = ckpt["args"]
seg_len = args.seg_len

in_dim = 2 * 18 * seg_len
model = PartialAutoregressiveFC(dim=in_dim, hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
                                droppout=args.droppout)
model.load_state_dict(ckpt["state_dict"])
model.to(args.device).eval()
trainer = SeeKerTrainer.__new__(SeeKerTrainer)
trainer.model = model

key = "validate" if split == "validation" else split
dataset_args = {"seg_len": seg_len, "dataset": args.dataset, "train_seg_conf_th": args.train_seg_conf_th,
                "seg_stride": 1, "vid_path": args.vid_path[key], "split": key}
ds = SkeletonSequenceDataset(args.pose_path[key], path_to_vid_dir=args.vid_path[key], evaluate=False,
                             filter_conf=args.filter_conf, **dataset_args)

losses = []
with torch.no_grad():
    for data_arr in DataLoader(ds, batch_size=1024, shuffle=False, num_workers=0):
        x = torch.permute(data_arr[0], (0, 2, 3, 1))[..., :2].to(args.device).float()
        losses.append(-trainer.joint_lnp(x).sum(-1).cpu())
losses = torch.cat(losses).numpy()
meta = ds.segs_meta

# Overlapping windows share frames, so one glitch shows up in ~seg_len neighbouring segments: report it once.
events = []
for i in np.argsort(-losses):
    clip, person = meta[i][1], int(meta[i][2])
    frame = int(meta[i][3]) + seg_len - 1  # the model scores the last frame of each window
    if any(c == clip and p == person and abs(f - frame) < seg_len for c, p, f, _ in events):
        continue
    events.append((clip, person, frame, losses[i]))
    if len(events) == top_n:
        break

print(f"\n{len(losses)} segments | above 0: {(losses > 0).sum()} | above 100: {(losses > 100).sum()}\n")
print(f"{'clip':<16}{'person':>7}{'frame':>8}{'time':>9}{'loss':>13}{'missing':>9}{'(0,0) joints':>14}")

pose_cache = {}
for clip, person, frame, loss in events:
    if clip not in pose_cache:
        with open(os.path.join(args.pose_path[key], f"{clip}_alphapose_tracked_person.json")) as f:
            pose_cache[clip] = json.load(f)
    track = pose_cache[clip][str(person)]
    window = [f"{t:05d}" for t in range(frame - seg_len + 1, frame + 1)]
    missing = sum(k not in track for k in window)
    zero_joints = [int(np.all(np.array(track[k]["keypoints"]).reshape(17, 3)[:, :2] == 0, axis=1).sum())
                   for k in window if k in track]
    mm, ss = divmod(frame / FPS, 60)
    print(f"{clip:<16}{person:>7}{frame:>8}{int(mm):>4}:{ss:04.1f}{loss:>13.1f}{missing:>6}/{seg_len}"
          f"{max(zero_joints, default=0):>10} max")
