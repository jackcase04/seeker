# Supplementing Emergency Stops with Flinch Detection using Skeleton-Based Computer Vision

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="results/frame.png" width="600">

## Getting Started

### 1. Installation

Clone the repository and install dependencies:

```bash
git clone git@github.com:yourusername/seeker.git
cd seeker
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Gathering clips

#### 2.1 Converting to proper format

Record the proper amount of clips for each configuration (train, validate, test), and place them in a folder in the root called `video/` (untracked by git).
If the videos were filmed on an iPhone, or another camera that uses `.mov` format, they must be converted to `.mp4` format. There is a helper script in the `bash` directory that can do this with `ffmpeg`.

- NOTE: Before running the script, ensure the `.mov` clips are in the `video/mov/` folder. The `.mp4` files will land in the `video/mp4` folder.

#### 2.2 Generating skeltons from clips

Once the `video/mp4/` folder is populated with `.mp4` videos, you can use the `bash/extract_poses.sh` script to extract all poses from the `.mp4` videos. This calls the `extract_poses.py` script for each `.mp4` in the folder. This will take a while. Once finished, all the JSON files for each `.mp4` will have a JSON in `data/workspace/pose/`. They will also have an annotated `.mp4` with the skeleton in `video/annotated`. These can be viewed to ensure the pipeline is working properly, then deleted if you like.

#### 2.3 Organize folders

Lastly, organize the folders for the next steps to work properly. In `data/workspace/pose/`, create `train`, `validation`, and `test` folders. Organize the JSON's into these folders accordingly. Do the same inside the `video/mp4/` folder, with `train`, `validation`, and `test` folders.

#### 2.4 Data cleaning

The data will also need to be cleaned, so run `python -m src.utils.clean_pose_json.py data/workspace/pose_raw data/workspace/pose video/mp4` to clean the data in place. This removes the first and last 6 seconds of the video, drops person with ID: 0, drops frames that teleport and latch onto another object, and merges all person id's into 1.

### 3. Training
```bash
python -m src.seeker --dataset workspace --seed 0 --model_lr 1e-4
```

### 4. Evaluation

#### 4.1 Base SeeKer Test:
```bash
python -m src.seeker --dataset workspace --checkpoint exp_dir/workspace/<checkpoint_folder>/checkpoint_best.pth
```

#### 4.2 Online SeeKer workspace Test:
```bash
python -m src.seeker_online_workspace --dataset workspace --checkpoint exp_dir/workspace/<checkpoint_folder>/checkpoint_best.pth
```

## Acknowledgments
This implementation is built upon the codebase from [SeeKer](https://github.com/adelic99/seeker)


## License
This project is released under the MIT License.
