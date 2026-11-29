import os
import json
import cv2
import numpy as np

def get_frame_count(vid):
    cap = cv2.VideoCapture("video/mp4/test/" + vid + ".mp4")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count

try:
    os.mkdir("data/workspace/gt/test/")
except:
    pass

with open("data/workspace/gt/labels.json", mode="r") as file:
    labels = json.load(file)

for k, v in labels.items():
    result = np.zeros(get_frame_count(k), dtype=np.int32)

    for start, end in v:
        result[start:end] = 1

    np.save("data/workspace/gt/test/" + k, result)

for vid in ["NormalTesting1", "NormalTesting2", "NormalTesting3"]:
    result = np.zeros(get_frame_count(vid), dtype=np.int32)

    np.save("data/workspace/gt/test/" + vid, result)