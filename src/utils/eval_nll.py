"""
Helper script to view the average training loss (NLL) of a checkpoint over every segment of a split,
instead of the last-batch value the training progress bar shows.

Usage:
    python -m src.eval_nll exp_dir/workspace/<timestamp>/checkpoint_best.pth train validation
"""

import sys
import torch
from torch.utils.data import DataLoader

from src.dataset import SkeletonSequenceDataset
from src.models.partial_autoregressive import PartialAutoregressiveFC
from src.training import SeeKerTrainer


def mean_nll(trainer, dataset, device):
    loader = DataLoader(dataset, batch_size=1024, shuffle=False, num_workers=0)
    total, count = 0.0, 0
    per_seg = []
    with torch.no_grad():
        for data_arr in loader:
            x = torch.permute(data_arr[0], (0, 2, 3, 1))[..., :2].to(device).float()
            nll = -trainer.joint_lnp(x).sum(-1)
            per_seg.append(nll.cpu())
            total += nll.sum().item()
            count += nll.shape[0]
    return total / count, torch.cat(per_seg)


ckpt_path, splits = sys.argv[1], sys.argv[2:]
ckpt = torch.load(ckpt_path, weights_only=False, map_location="cpu")
args = ckpt["args"]

in_dim = 2 * 18 * args.seg_len
model = PartialAutoregressiveFC(dim=in_dim, hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
                                droppout=args.droppout)
model.load_state_dict(ckpt["state_dict"])
model.to(args.device).eval()
trainer = SeeKerTrainer.__new__(SeeKerTrainer)
trainer.model = model
print(f"checkpoint: {ckpt_path} (epoch {ckpt['epoch']})")

for split in splits:
    key = "validate" if split == "validation" else split
    dataset_args = {"seg_len": args.seg_len, "dataset": args.dataset, "train_seg_conf_th": args.train_seg_conf_th,
                    "seg_stride": 1, "vid_path": args.vid_path[key], "split": key}
    ds = SkeletonSequenceDataset(args.pose_path[key], path_to_vid_dir=args.vid_path[key], evaluate=False,
                                 filter_conf=args.filter_conf, **dataset_args)
    avg, per_seg = mean_nll(trainer, ds, args.device)
    print(f"[{split}] segments: {len(ds)} | mean loss: {avg:.2f} | median: {per_seg.median():.2f} "
          f"| worst 1%: {per_seg.quantile(0.99):.2f} | last-batch size in training: {len(ds) % 1024}")
