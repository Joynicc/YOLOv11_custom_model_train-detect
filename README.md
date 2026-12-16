<div align="center">

# Road User Detection and Tracking with YOLO

Train a custom YOLO detector for road users, then track every object across one video or a whole folder of them.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-0B23A9)
![Trackers](https://img.shields.io/badge/Trackers-ByteTrack%20%7C%20BoT--SORT-2E8B57)

<img src="output.png" alt="Street scene with tracked cars, pedestrians and a shuttle, each with a class label and ID" width="100%">

<em>One frame of the tracking output: each object has a class and an ID that follows it through the video.</em>

</div>

## Overview

The project has two scripts:

| Script | What it does |
|---|---|
| [`train.py`](train.py) | Fine-tunes a pretrained YOLO model on your own dataset |
| [`detection_and_tracking.py`](detection_and_tracking.py) | Detects and tracks objects in recorded videos, and saves a CSV and, optionally, an annotated video |

The model was trained on five classes, seen mostly from fixed street cameras:

| ID | Class | Training instances |
|:-:|---|--:|
| 0 | car | 458 |
| 1 | shuttle | 85 |
| 2 | person | 165 |
| 3 | rider | 57 |
| 4 | truck | 10 |

`shuttle` is a small autonomous passenger shuttle, and `rider` is a person on a bike, scooter or motorcycle.

## Contents

- [Installation](#installation)
- [Training](#training)
- [Detection and tracking](#detection-and-tracking)
- [Output files](#output-files)
- [Training results](#training-results)
- [Project structure](#project-structure)
- [Credits](#credits)
- [License](#license)

## Installation

Python 3.9 or newer is needed. An NVIDIA GPU is strongly recommended for training.

```bash
git clone <repository-url>
cd <repository-folder>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

For GPU support, install the PyTorch build that matches your CUDA version first, following the [PyTorch instructions](https://pytorch.org/get-started/locally/).

## Training

### 1. Prepare the dataset

Put each image next to a `.txt` label file with the same name:

```text
dataset/
├── train/
│   ├── 001.jpg
│   ├── 001.txt
│   └── ...
└── val/
    ├── 101.jpg
    ├── 101.txt
    └── ...
```

Labels use the YOLO format, one object per line, with coordinates normalised to 0–1:

```text
<class_id> <x_center> <y_center> <width> <height>
```

An image without a label file is treated as background. The dataset used here is not included in the repository.

### 2. Edit `data.yaml`

```yaml
train: dataset/train
val: dataset/val

nc: 5
names: ["car", "shuttle", "person", "rider", "truck"]
```

For your own classes, change `nc` and `names`. The order of the names must match the class IDs in the labels.

### 3. Train

```bash
python train.py --data data.yaml --model yolo11m.pt --device 0
```

The pretrained weights are downloaded on the first run. Any Ultralytics detection model can be the starting point, for example YOLOv8m:

```bash
python train.py --data data.yaml --model yolov8m.pt --device 0
```

If you run out of GPU memory, lower `--batch` or `--imgsz`. The best weights are saved as `weights/best.pt` inside the run folder, and the path is printed at the end.

<details>
<summary><b>All training options</b></summary>

| Option | Default | Description |
|---|---|---|
| `--model` | `yolo11m.pt` | Pretrained weights to start from |
| `--data` | `data.yaml` | Dataset config |
| `--epochs` | `100` | Number of epochs |
| `--batch` | `8` | Batch size |
| `--imgsz` | `1280` | Training image size |
| `--device` | `0` | `cpu`, `mps`, a GPU index, or several such as `0,1` |
| `--workers` | `0` | Dataloader workers, raise it to load data faster |
| `--patience` | `100` | Stop after this many epochs without improvement |
| `--project` | Ultralytics default | Output folder |
| `--name` | Ultralytics default | Run name |
| `--resume` | off | Resume a run, with `--model` pointing to its `last.pt` |

</details>

## Detection and tracking

Trained weights are included in [`weights/best.pt`](weights/best.pt), so you can run the tracker without training first. To use your own model, pass its path to `--model`.

### One video

```bash
python detection_and_tracking.py \
    --model weights/best.pt \
    --input path/to/video.mp4 \
    --device 0 \
    --save-video
```

### A folder of videos

Pass a folder to process every video directly inside it. Track IDs restart for each video.

```bash
python detection_and_tracking.py \
    --model weights/best.pt \
    --input path/to/videos/ \
    --outdir results/ \
    --device 0 \
    --save-video
```

Supported extensions are `.mp4`, `.avi`, `.mov`, `.mkv`, `.m4v` and `.webm`.

### More examples

```bash
# Use BoT-SORT instead of ByteTrack
python detection_and_tracking.py --model weights/best.pt --input video.mp4 --tracker botsort.yaml

# Keep only cars, people and riders
python detection_and_tracking.py --model weights/best.pt --input video.mp4 --classes 0 2 3

# Lower the confidence threshold and set the real frame rate of the recording
python detection_and_tracking.py --model weights/best.pt --input video.mp4 --conf 0.2 --fps 8.05
```

`--fps` is useful for camera recordings whose file reports the wrong frame rate. It changes the timestamps in the CSV and the speed of the saved video, not which frames are processed.

### All options

| Option | Default | Description |
|---|---|---|
| `--model` | required | YOLO weights (`.pt`) |
| `--input` | required | Video file, or a folder of videos |
| `--outdir` | `results` | Output folder, created if missing |
| `--tracker` | `bytetrack.yaml` | `bytetrack.yaml`, `botsort.yaml` or your own config |
| `--device` | `cpu` | `cpu`, `mps`, or a GPU index such as `0` |
| `--fps` | from the video | Override the frame rate |
| `--conf` | `0.5` | Confidence threshold |
| `--iou` | `0.7` | IoU threshold for non-maximum suppression |
| `--imgsz` | `1280` | Inference image size |
| `--classes` | all | Class IDs to keep |
| `--save-video` | off | Save the annotated video |
| `--no-csv` | off | Do not save the CSV |
| `--show` | off | Live preview, press ESC to stop the current video (needs a display) |
| `--log-every` | `200` | Print progress every N frames, `0` to disable |

## Output files

Files are named after the video and the tracker:

```text
results/
├── video_bytetrack.csv
└── video_bytetrack.mp4      # with --save-video
```

The CSV has one row per detected object per frame:

| Column | Description |
|---|---|
| `frame` | Frame number, starting from 0 |
| `t_sec` | Time in seconds, `frame / fps` |
| `class_id`, `class_name` | Detected class |
| `object_id` | Track ID, or `-1` if no ID is assigned yet |
| `x1`, `y1`, `x2`, `y2` | Bounding box corners in pixels |
| `cx`, `cy` | Centre of the box |
| `bx`, `by` | Bottom centre of the box |
| `conf` | Detection confidence |

The bottom centre is roughly where the object touches the ground, so it is the point to use when projecting tracks onto a map with a homography.

## Training results

Two model sizes were trained for 100 epochs at image size 1280 with batch size 8. These are the validation metrics at each model's best epoch:

| Model | Precision | Recall | mAP50 | mAP50-95 | Weights |
|---|:-:|:-:|:-:|:-:|---|
| YOLO11l | 0.843 | 0.796 | 0.852 | 0.641 | [`weights/best.pt`](weights/best.pt) |
| YOLO11m | 0.815 | 0.818 | 0.841 | 0.648 | not included |

The two perform about the same. The plots and per-class figures below are from the YOLO11m run.

### Training curves

<img src="train_result/11m/results.png" alt="Loss, precision, recall and mAP over 100 epochs" width="100%">

### Precision–recall and F1

<table>
  <tr>
    <td width="50%"><img src="train_result/11m/BoxPR_curve.png" alt="Precision-recall curve for each class"></td>
    <td width="50%"><img src="train_result/11m/BoxF1_curve.png" alt="F1 score against confidence for each class"></td>
  </tr>
  <tr>
    <td align="center">Precision–recall curve</td>
    <td align="center">F1 against confidence</td>
  </tr>
</table>

| Class | AP50 |
|---|--:|
| rider | 0.976 |
| shuttle | 0.910 |
| car | 0.853 |
| person | 0.846 |
| truck | 0.620 |

F1 peaks at 0.82 with a confidence of 0.29, and stays close to that up to about 0.5. Lower `--conf` towards 0.3 if objects are being missed.

### Confusion matrix

<table>
  <tr>
    <td width="50%"><img src="train_result/11m/confusion_matrix.png" alt="YOLO11m confusion matrix with object counts"></td>
    <td width="50%"><img src="train_result/11m/confusion_matrix_normalized.png" alt="YOLO11m confusion matrix normalised by true class"></td>
  </tr>
  <tr>
    <td align="center">Number of objects</td>
    <td align="center">Normalised by true class</td>
  </tr>
</table>

Columns are the true classes and rows are the predictions. The `background` row counts missed objects, and the `background` column counts false detections.

- **Shuttles** are found most reliably: 20 of 21 are correct.
- **Cars and people** are rarely confused with other classes. Most errors are missed objects: 20 of 143 cars and 13 of 54 people.
- **Riders** are all detected, but 2 of 11 are classified as `person`.
- **Trucks** are classified as `car` in 2 of 4 cases. With so few examples, this is only a rough indication.
- **False detections** are mostly cars: 36 of 48.

### Validation predictions

<div align="center">
<img src="assets/val_predictions.jpg" alt="Model predictions on validation images from a street camera" width="75%">
</div>

### Dataset distribution

<div align="center">
<img src="train_result/11m/labels.jpg" alt="Instances per class, with box positions and sizes" width="60%">
</div>

### Limitations

- The dataset is small and unbalanced. `truck` has only 10 training instances and is the weakest class.
- Most boxes are small compared with the image, which is why the default image size is 1280.
- Validation images come largely from the same kind of camera views as the video shown above. Expect lower accuracy on very different scenes unless you add your own images.

The full YOLO11m log is in [`results.csv`](train_result/11m/results.csv) and the settings are in [`args.yaml`](train_result/11m/args.yaml).

## Project structure

```text
├── train.py                     # training
├── detection_and_tracking.py    # detection and tracking
├── data.yaml                    # dataset paths and class names
├── requirements.txt
├── output.png                   # example output frame
├── weights/best.pt              # trained YOLO11l model
├── assets/                      # README images
├── dataset/                     # put your images and labels here
└── train_result/11m/            # YOLO11m training plots, log and settings
```

## Credits

- **[Ultralytics](https://github.com/ultralytics/ultralytics)**: the YOLO models, the training code and the tracker integration. `train.py` is a thin command-line wrapper around the Ultralytics training API, and all credit for the training pipeline goes to its authors.
- **[ByteTrack](https://github.com/ifzhang/ByteTrack)**: Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022.
- **[BoT-SORT](https://github.com/NirAharon/BoT-SORT)**: Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022.

If you use this work in research, please also cite Ultralytics YOLO:

```bibtex
@software{yolo11_ultralytics,
  author  = {Glenn Jocher and Jing Qiu},
  title   = {Ultralytics YOLO11},
  version = {11.0.0},
  year    = {2024},
  url     = {https://github.com/ultralytics/ultralytics},
  license = {AGPL-3.0}
}
```

## License

Ultralytics YOLO is released under the [AGPL-3.0 license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE), with a separate enterprise license for commercial use. Check its terms before using this project or models trained with it.
