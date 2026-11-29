"""
This script is used to clean the JSON data after having generated the "raw" JSONs from the video
When doing training, the first 6 and last 6 seconds of the videos are dropped since I was walking to and from the camera. Ids with 0 are also dropped.
Also, frames where the filter "jumps" (a track's skeleton teleports and latches onto another object) are dropped as well
All tracks are merged into a single person "1" since each clip contains only one worker. Per frame, the detection
closest to the last kept skeleton is chosen.

Usage:
    python -m src.utils.clean_pose_json data/workspace/pose_raw data/workspace/pose video/mp4
"""

import json
import math
import os
import sys
from statistics import median

import cv2

FPS = 30
TRIM_SECONDS = 6
MAX_JUMP = 0.5      # max center movement per frame, in body heights of the last kept frame
RESET_AFTER = 15    # after this many rejections in a row, accept the new position as real


def center(pose):
    kp = pose["keypoints"]
    return median(kp[0::3]), median(kp[1::3])


def height(pose):
    ys = pose["keypoints"][1::3]
    return max(ys) - min(ys)


def merge_and_filter(tracks):
    by_frame = {}
    for frames in tracks.values():
        for k, pose in frames.items():
            by_frame.setdefault(k, []).append(pose)

    kept = {}
    ref = None          # last kept pose and its frame number
    rejected_run = 0    # consecutive frames rejected since ref
    for k in sorted(by_frame, key=int):
        if ref is None:
            pick = max(by_frame[k], key=lambda p: p["scores"])
        else:
            rx, ry = center(ref)
            pick = min(by_frame[k], key=lambda p: math.dist(center(p), (rx, ry)))
            undetected_gap = (int(k) - ref_k) - rejected_run   # rejected frames don't earn extra allowance
            if rejected_run < RESET_AFTER and math.dist(center(pick), (rx, ry)) > MAX_JUMP * height(ref) * undetected_gap:
                rejected_run += 1
                continue
        kept[k] = pick
        ref, ref_k = pick, int(k)
        rejected_run = 0
    return kept


in_root, out_root, video_dir = sys.argv[1:4]
trim = FPS * TRIM_SECONDS

videos = {vf[:-4]: os.path.join(vdir, vf)
          for vdir, _, vfiles in os.walk(video_dir) for vf in vfiles if vf.endswith(".mp4")}

trim_ranges = {}
for dirpath, _, filenames in os.walk(in_root):
    for fn in sorted(filenames):
        clip = fn.replace("_alphapose_tracked_person.json", "")
        cap = cv2.VideoCapture(videos[clip])
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        first, last = trim, n_frames - 1 - trim

        with open(os.path.join(dirpath, fn)) as f:
            d = json.load(f)

        trimmed = {p: {k: v for k, v in frames.items() if first <= int(k) <= last}
                   for p, frames in d.items() if p != "0"}
        kept = merge_and_filter(trimmed)
        n_dropped = len({k for frames in trimmed.values() for k in frames}) - len(kept)

        out_dir = os.path.join(out_root, os.path.relpath(dirpath, in_root))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, fn), "w") as f:
            json.dump({"1": kept}, f)

        trim_ranges[clip] = [first, last]
        print(f"{clip}: kept frames {first}-{last} | jump frames dropped {n_dropped}")

with open(os.path.join(out_root, "trim_ranges.json"), "w") as f:
    json.dump(trim_ranges, f, indent=2)
