#!/usr/bin/env python3
"""Detect and track objects in a video, or in every video of a folder.

Examples:
    python detection_and_tracking.py --model best.pt --input video.mp4 --save-video
    python detection_and_tracking.py --model best.pt --input videos/ --device 0

Outputs are named after the video and the tracker, e.g. video_bytetrack.csv.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}

CSV_HEADER = [
    "frame", "t_sec", "class_id", "class_name", "object_id",
    "x1", "y1", "x2", "y2", "cx", "cy", "bx", "by", "conf",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO detection and tracking on recorded videos.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True, help="YOLO weights (.pt)")
    p.add_argument("--input", required=True,
                   help="video file, or a folder containing videos")
    p.add_argument("--outdir", default="results", help="output folder")
    p.add_argument("--tracker", default="bytetrack.yaml",
                   help="bytetrack.yaml, botsort.yaml or a custom .yaml")
    p.add_argument("--device", default="cpu", help="'cpu', 'mps', '0' or '0,1'")
    p.add_argument("--fps", type=float, default=None,
                   help="override the video FPS (output video and t_sec column)")
    p.add_argument("--conf", type=float, default=0.5, help="confidence threshold")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=1280, help="inference image size")
    p.add_argument("--classes", type=int, nargs="+", default=None,
                   help="class ids to keep, e.g. --classes 0 2 3")
    p.add_argument("--save-video", action="store_true", help="write the annotated video")
    p.add_argument("--no-csv", action="store_true", help="do not write the CSV")
    p.add_argument("--show", action="store_true",
                   help="preview window, ESC to stop (needs a display)")
    p.add_argument("--log-every", type=int, default=200,
                   help="print progress every N frames, 0 to disable")
    return p.parse_args()


def find_videos(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        sys.exit(f"[error] input not found: {path}")

    videos = sorted(f for f in path.iterdir()
                    if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        sys.exit(f"[error] no videos in {path}")

    # Outputs are named after the stem, so a.mp4 and a.avi would overwrite each other.
    if len({v.stem.lower() for v in videos}) < len(videos):
        sys.exit("[error] some videos share the same name with different extensions")
    return videos


def probe_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, frames


def class_color(cls):
    return (37 * cls) % 255, (17 * cls) % 255, (97 * cls) % 255


def draw_box(img, box, label, color):
    x1, y1, x2, y2 = (int(v) for v in box)
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.rectangle(img, (x1, max(0, y1 - th - baseline - 6)), (x1 + tw + 8, y1), color, -1)
    cv2.putText(img, label, (x1 + 4, max(th, y1 - 5)), font, scale,
                (255, 255, 255), thickness, cv2.LINE_AA)


def process_video(model, video, outdir, args):
    """Track one video. Returns False if it was skipped or stopped with ESC."""
    info = probe_video(video)
    if info is None:
        print(f"[error] could not open {video}, skipping")
        return False

    video_fps, total_frames = info
    fps = args.fps or video_fps
    if not fps or fps <= 0:
        fps = 30.0
        print("[warn] FPS not found, using 30. Set it with --fps.")

    base = outdir / f"{video.stem}_{Path(args.tracker).stem}"
    video_out = Path(f"{base}.mp4")
    csv_out = Path(f"{base}.csv")
    if args.save_video and video_out.resolve() == video.resolve():
        sys.exit(f"[error] output would overwrite the input: {video}")

    print(f"\n[info] {video.name}: {total_frames or '?'} frames, {fps:.2f} FPS")

    # persist=False gives each video a fresh tracker, so IDs restart from 1.
    results = model.track(
        source=str(video),
        tracker=args.tracker,
        stream=True,
        persist=False,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        classes=args.classes,
        verbose=False,
    )

    draw = args.save_video or args.show
    writer = csv_file = csv_writer = None
    frame = detections = 0
    completed = True
    start = time.perf_counter()

    try:
        if not args.no_csv:
            csv_file = open(csv_out, "w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(CSV_HEADER)

        for r in results:
            img = r.orig_img.copy() if draw else None

            if args.save_video and writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(str(video_out),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    sys.exit(f"[error] could not write {video_out}")

            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                cls = int(b.cls[0])
                name = model.names[cls]
                # The tracker may not have assigned an ID yet.
                track_id = int(b.id[0]) if b.id is not None else -1
                detections += 1

                if csv_writer:
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    coords = (x1, y1, x2, y2, cx, cy, cx, y2)
                    csv_writer.writerow([
                        frame, f"{frame / fps:.4f}", cls, name, track_id,
                        *(f"{v:.2f}" for v in coords),
                        f"{float(b.conf[0]):.4f}",
                    ])

                if draw:
                    draw_box(img, (x1, y1, x2, y2), f"{name} ID:{track_id}", class_color(cls))

            if writer:
                writer.write(img)

            frame += 1

            if args.show:
                cv2.imshow("Tracking", img)
                if cv2.waitKey(1) == 27:
                    completed = False
                    break

            if args.log_every and frame % args.log_every == 0:
                speed = frame / (time.perf_counter() - start)
                print(f"[{frame}/{total_frames or '?'}] {speed:.2f} FPS, {detections} detections")
    finally:
        # Also runs on Ctrl-C, so partial results are kept.
        if writer:
            writer.release()
        if csv_file:
            csv_file.close()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start
    print(f"[done] {frame} frames, {detections} detections in {elapsed:.1f} s "
          f"({frame / elapsed:.2f} FPS, {frame / fps / elapsed:.2f}x realtime)")
    if args.save_video:
        print(f"       video: {video_out}")
    if csv_writer:
        print(f"       csv:   {csv_out}")
    return completed


def main():
    args = parse_args()

    model_path = Path(args.model).expanduser()
    if not model_path.is_file():
        sys.exit(f"[error] weights not found: {model_path}")

    videos = find_videos(Path(args.input).expanduser())
    outdir = Path(args.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[info] {len(videos)} video(s), model {model_path.name}, "
          f"tracker {args.tracker}, device {args.device}")

    model = YOLO(str(model_path))
    incomplete = []
    try:
        for video in videos:
            if not process_video(model, video, outdir, args):
                incomplete.append(video.name)
    except KeyboardInterrupt:
        sys.exit("\n[info] interrupted, partial results were saved")

    if incomplete:
        sys.exit(f"[warn] not fully processed: {', '.join(incomplete)}")


if __name__ == "__main__":
    main()
