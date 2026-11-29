"""
This script is used to clean the JSON data after having generated the "raw" JSONs from the video
When doing training, the first 6 and last 6 seconds of the videos are dropped since I was walking to and from the camera. Ids with 0 are also dropped.
Also, frames where the filter "jumps" (a track's skeleton teleports and latches onto another object) are dropped as well

Usage:
    python src/clean_pose_json.py data/workspace/pose_raw data/workspace/pose video/mp4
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


def center_and_height(keypoints):
    xs, ys = keypoints[0::3], keypoints[1::3]
    return (median(xs), median(ys)), max(ys) - min(ys)


def drop_jumps(frames):
    """Return (kept_frames, dropped_frame_numbers) for one person's {frame_key: pose} dict."""
    kept = {}
    ref = None          # (cx, cy, height, frame) of the last kept frame
    rejected_run = 0    # consecutive frames rejected since ref
    for k in sorted(frames, key=int):
        (cx, cy), h = center_and_height(frames[k]["keypoints"])
        if ref is not None and rejected_run < RESET_AFTER:
            rx, ry, rh, rk = ref
            undetected_gap = (int(k) - rk) - rejected_run
            if math.hypot(cx - rx, cy - ry) > MAX_JUMP * max(rh, 1.0) * undetected_gap:
                rejected_run += 1
                continue
        kept[k] = frames[k]
        ref = (cx, cy, h, int(k))
        rejected_run = 0
    dropped = sorted(int(k) for k in frames if k not in kept)
    return kept, dropped


def to_ranges(nums):
    """[5, 6, 7, 20] -> [(5, 7), (20, 20)]"""
    ranges = []
    for n in nums:
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], n)
        else:
            ranges.append((n, n))
    return ranges


def timestamp(frame):
    s = frame / FPS
    return f"{int(s // 60)}:{s % 60:04.1f}"

in_root, out_root, video_dir = sys.argv[1:4]
if os.path.abspath(in_root) == os.path.abspath(out_root):
    sys.exit("input and output roots must differ so the raw JSONs are kept")

trim = FPS * TRIM_SECONDS
trim_ranges = {}

videos = {}
for vdir, _, vfiles in os.walk(video_dir):
    for vf in vfiles:
        if vf.endswith(".mp4"):
            videos[vf[:-4]] = os.path.join(vdir, vf)

for dirpath, _, filenames in os.walk(in_root):
    for fn in sorted(filenames):
        if not fn.endswith("_alphapose_tracked_person.json"):
            continue
        clip = fn.replace("_alphapose_tracked_person.json", "")

        if clip not in videos:
            sys.exit(f"{clip}: no {clip}.mp4 found anywhere under {video_dir}")
        cap = cv2.VideoCapture(videos[clip])
        if not cap.isOpened():
            sys.exit(f"{clip}: OpenCV couldn't open {videos[clip]}")
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if n_frames <= 2 * trim:
            sys.exit(f"{clip}: video has {n_frames} frames, can't trim {trim} from each end")
        first, last = trim, n_frames - 1 - trim

        with open(os.path.join(dirpath, fn)) as f:
            d = json.load(f)

        cleaned = {}
        n_jumps = 0
        jump_lines = []
        for person, frames in d.items():
            if person == "0":
                continue
            kept = {k: v for k, v in frames.items() if first <= int(k) <= last}
            kept, dropped = drop_jumps(kept)
            n_jumps += len(dropped)
            for a, b in to_ranges(dropped):
                jump_lines.append(f"    person {person}: frames {a}-{b} ({timestamp(a)}, {b - a + 1} frames)")
            if kept:
                cleaned[person] = kept

        out_dir = os.path.join(out_root, os.path.relpath(dirpath, in_root))
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, fn), "w") as f:
            json.dump(cleaned, f)

        trim_ranges[clip] = [first, last]
        n_in = sum(len(v) for v in d.values())
        n_out = sum(len(v) for v in cleaned.values())
        print(f"{clip}: kept frames {first}-{last} of {n_frames} | detections {n_in} -> {n_out} "
              f"| tracks {len(d)} -> {len(cleaned)} | jump frames dropped {n_jumps}")
        for line in jump_lines:
            print(line)

with open(os.path.join(out_root, "trim_ranges.json"), "w") as f:
    json.dump(trim_ranges, f, indent=2)
