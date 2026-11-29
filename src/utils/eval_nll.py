"""
Helper script to view the average training loss (NLL) of a checkpoint over every segment of a split,
instead of the last-batch value the training progress bar shows.

Usage:
    python -m src.utils.eval_nll exp_dir/workspace/<timestamp>/checkpoint_best.pth train validation
"""

import sys
import torch
from torch.utils.data import DataLoader

from src.dataset import SkeletonSequenceDataset
from src.models.partial_autoregressive import PartialAutoregressiveFC
from src.training import SeeKerTrainer

ckpt_path, splits = sys.argv[1], sys.argv[2:]
ckpt = torch.load(ckpt_path, weights_only=False)
args = ckpt["args"]

in_dim = 2 * 18 * args.seg_len
model = PartialAutoregressiveFC(dim=in_dim, hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
                                droppout=args.droppout)
model.load_state_dict(ckpt["state_dict"])
model.to(args.device).eval()
trainer = SeeKerTrainer.__new__(SeeKerTrainer)
trainer.model = model

for split in splits:
    key = "validate" if split == "validation" else split
    ds = SkeletonSequenceDataset(args.pose_path[key], seg_len=args.seg_len, dataset=args.dataset)
    losses = []
    with torch.no_grad():
        for data_arr in DataLoader(ds, batch_size=1024):
            x = torch.permute(data_arr[0], (0, 2, 3, 1))[..., :2].to(args.device).float()
            losses.append(-trainer.joint_lnp(x).sum(-1).cpu())
    losses = torch.cat(losses)
    print(f"[{split}] segments: {len(ds)} | mean: {losses.mean():.2f} | median: {losses.median():.2f} "
          f"| worst 1%: {losses.quantile(0.99):.2f}")
