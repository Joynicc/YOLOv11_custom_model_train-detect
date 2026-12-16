#!/usr/bin/env python3
"""Fine-tune an Ultralytics YOLO model on a custom dataset.

Training itself is done by Ultralytics (https://github.com/ultralytics/ultralytics).
This script only exposes the options we change between runs.

Example:
    python train.py --data data.yaml --model yolo11m.pt --device 0
"""

import argparse

from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(
        description="Train a YOLO detector on a custom dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", default="yolo11m.pt",
                   help="pretrained weights to start from, e.g. yolo11m.pt or yolov8m.pt")
    p.add_argument("--data", default="data.yaml", help="dataset config")
    p.add_argument("--epochs", type=int, default=100, help="number of epochs")
    p.add_argument("--batch", type=int, default=8, help="batch size")
    p.add_argument("--imgsz", type=int, default=1280, help="training image size")
    p.add_argument("--device", default="0", help="'cpu', 'mps', '0' or '0,1'")
    p.add_argument("--workers", type=int, default=0, help="dataloader workers")
    p.add_argument("--patience", type=int, default=100,
                   help="stop after this many epochs without improvement")
    p.add_argument("--project", default=None,
                   help="output folder (Ultralytics default if not set)")
    p.add_argument("--name", default=None, help="run name")
    p.add_argument("--resume", action="store_true",
                   help="resume an interrupted run, with --model pointing to its last.pt")
    return p.parse_args()


def main():
    args = vars(parse_args())
    model = YOLO(args.pop("model"))
    model.train(**args)
    print(f"Best weights: {model.trainer.best}")


# The guard is required on Windows, where dataloader workers re-import this file.
if __name__ == "__main__":
    main()
