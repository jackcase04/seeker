import json
import os
import numpy as np
import torch

from torch.utils.data import DataLoader
from src.dataset import SkeletonSequenceDataset
from src.models.partial_autoregressive import PartialAutoregressiveFC
from src.training import SeeKerTrainer
from src.args import init_parser

parser = init_parser()
cli_args = parser.parse_args()

N = 3  # frames in a row above the threshold to raise an alarm
COOLDOWN = 60

ckpt_path = cli_args.checkpoint
dataset_path = cli_args.dataset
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

ds = SkeletonSequenceDataset(args.pose_path["test"], seg_len=seg_len, dataset=args.dataset)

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
        if run == N and (not alarms or frame - alarms[-1] > COOLDOWN):
            alarms.append(frame)
    return alarms

def total_alarms(threshold):
    return sum(len(alarm_frames(scores, threshold, N)) for scores in clip_scores.values())

clip_scores = {}
for i in range(len(losses)):
    clip = ds.segs_meta[i][1]
    frame = int(ds.segs_meta[i][3]) + seg_len - 1

    if clip not in clip_scores:
        clip_scores[clip] = {}

    clip_scores[clip][frame] = losses[i]

threshold = 370.4

with open("data/" + dataset_path + "/gt/labels.json", mode="r") as file:
    labels = json.load(file)

def evaluate(threshold):
    total_alarms_detected = 0
    total_flinches = 0
    false_alarms = 0

    for clip in clip_scores:
        flinches = labels.get(clip, [])
        alarms = alarm_frames(clip_scores[clip], threshold, N)
        
        # for frame in alarms:
        for flinch in flinches:
            total_flinches += 1
            first_hit = None

            for a in alarms:
                if flinch[0] <= a <= flinch[1]:
                    first_hit = a
                    break

            if first_hit is not None:
                total_alarms_detected += 1
                # print(f"{clip} flinch at {flinch[0]}: detected, latency {(a - flinch[0]) / 30:.2f} s")
            # else:
                # print(f"{clip} flinch at {flinch[0]}: missed")

        for a in alarms:
            inside = False
            for flinch in flinches:
                if flinch[0] <= a <= flinch[1]:
                    inside = True
                    break

            if not inside:
                false_alarms += 1
                # print(f"{clip} false alarm at frame {a}")

    # print(f"\nDetected {total_alarms_detected} / {total_flinches} ({(total_alarms_detected / total_flinches) * 100}%)\n")
    return total_alarms_detected, false_alarms

# evaluate(threshold)

with open("data/workspace/pose/trim_ranges.json") as f:
    trim_ranges = json.load(f)

hours = 0
for clip in clip_scores:
    first, last = trim_ranges[clip]
    hours += (last - first + 1) / 30 / 3600

results = {}

for local_threshold in range(-50, 410, 10):
    results[local_threshold] = {}
    alarms_detected, false_alarms_detected = evaluate(local_threshold)
    results[local_threshold]["detected"] = (alarms_detected / 22.0) * 100
    results[local_threshold]["false_alarms"] = false_alarms_detected / hours

with open("results/result.json", mode="w") as file:
    json.dump(results, file)