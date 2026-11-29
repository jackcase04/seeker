"""
Helper script to list the moments a checkpoint finds most surprising in a split, with the
video timestamp of each and a check of the pose data at that moment.

Usage:
    python -m src.utils.find_worst_segments exp_dir/workspace/<timestamp>/checkpoint_best.pth validation [top_n]
"""

import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import SkeletonSequenceDataset
from src.models.partial_autoregressive import PartialAutoregressiveFC
from src.training import SeeKerTrainer

ckpt_path, split = sys.argv[1], sys.argv[2]
top_n = int(sys.argv[3]) if len(sys.argv) > 3 else 15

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

key = "validate" if split == "validation" else split
ds = SkeletonSequenceDataset(args.pose_path[key], seg_len=seg_len, dataset=args.dataset)

losses = []
with torch.no_grad():
    for data_arr in DataLoader(ds, batch_size=1024):
        x = torch.permute(data_arr[0], (0, 2, 3, 1))[..., :2].to(args.device).float()
        losses.append(-trainer.joint_lnp(x).sum(-1).cpu())
losses = torch.cat(losses).numpy()

# Overlapping windows share frames, so one moment shows up in ~seg_len neighbouring segments: report it once.
events = []
for i in np.argsort(-losses):
    clip = ds.segs_meta[i][1]
    frame = int(ds.segs_meta[i][3]) + seg_len - 1  # the model scores the last frame of each window
    if not any(c == clip and abs(f - frame) < seg_len for c, f, _ in events):
        events.append((clip, frame, losses[i]))
    if len(events) == top_n:
        break

print(f"\n{len(losses)} segments | above 0: {(losses > 0).sum()} | above 100: {(losses > 100).sum()}\n")
for clip, frame, loss in events:
    mm, ss = divmod(frame / 30, 60)
    print(f"{clip:<16}{frame:>8}{int(mm):>4}:{ss:04.1f}{loss:>13.1f}")
