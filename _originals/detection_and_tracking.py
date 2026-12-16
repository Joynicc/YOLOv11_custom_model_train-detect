#!/usr/bin/env python3
"""
benchmark_offline.py — offline YOLO detection + tracking on a recorded video.

Example
-------
python benchmark_offline.py \
    --model best.pt \
    --input /srv/IN2CCAM-TOmove-camera/yolo/rtsp_tests/20260331_091054.mp4 \
    --device 0 --fps 8.05 --save-video

Outputs are named after the input video plus the tracker used, e.g.
    20260331_091054_bytetrack.mp4
    20260331_091054_bytetrack.csv
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


# ==========================================================
# CLI
# ==========================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="Offline YOLO tracking benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True,
                   help="Path to the YOLO weights (.pt).")
    p.add_argument("--input", required=True,
                   help="Path to the input video file.")
    p.add_argument("--tracker", default="bytetrack.yaml",
                   help="Tracker config: bytetrack.yaml, botsort.yaml, "
                        "or a path to your own .yaml.")
    p.add_argument("--device", default="cpu",
                   help="'cpu', 'mps', a GPU index like '0', or '0,1'.")
    p.add_argument("--fps", type=float, default=None,
                   help="Override the FPS used for the output video and for "
                        "the t_sec column. Defaults to the FPS reported by "
                        "the input container.")
    p.add_argument("--conf", type=float, default=0.5,
                   help="Detection confidence threshold.")
    p.add_argument("--iou", type=float, default=0.7,
                   help="NMS IoU threshold.")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="Inference image size.")
    p.add_argument("--classes", type=int, nargs="+", default=None,
                   help="Optional list of class ids to keep, e.g. --classes 0 2 3")
    p.add_argument("--outdir", default=".",
                   help="Directory where the video/CSV are written.")
    p.add_argument("--save-video", action="store_true",
                   help="Write the annotated video. Off by default.")
    p.add_argument("--no-csv", action="store_true",
                   help="Skip writing the CSV.")
    p.add_argument("--show", action="store_true",
                   help="Display a preview window (needs a display; do not "
                        "use over plain SSH).")
    p.add_argument("--log-every", type=int, default=200,
                   help="Print a progress line every N frames.")
    return p.parse_args()


def parse_device(d: str):
    """'0' -> 0, '0,1' -> [0, 1], 'cpu' -> 'cpu'."""
    d = d.strip()
    if d.lower() in ("cpu", "mps"):
        return d.lower()
    parts = [x.strip() for x in d.split(",") if x.strip()]
    if parts and all(x.isdigit() for x in parts):
        return int(parts[0]) if len(parts) == 1 else [int(x) for x in parts]
    return d


def get_color(cls: int):
    return ((37 * cls) % 255, (17 * cls) % 255, (97 * cls) % 255)


# ==========================================================
# Main
# ==========================================================
def main():
    args = parse_args()

    in_path = Path(args.input).expanduser()
    if not in_path.is_file():
        sys.exit(f"[error] input video not found: {in_path}")

    model_path = Path(args.model).expanduser()
    if not model_path.is_file():
        sys.exit(f"[error] model weights not found: {model_path}")

    outdir = Path(args.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------
    # Output naming: <input stem>_<tracker stem>
    # ------------------------------------------------------
    tracker_tag = Path(args.tracker).stem          # bytetrack.yaml -> bytetrack
    base_name = f"{in_path.stem}_{tracker_tag}"
    output_video = outdir / f"{base_name}.mp4"
    output_csv = outdir / f"{base_name}.csv"

    # ------------------------------------------------------
    # Probe the source
    # ------------------------------------------------------
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        sys.exit(f"[error] could not open video: {in_path}")
    container_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()

    fps = args.fps if args.fps else container_fps
    if not fps or fps <= 0:
        fps = 30.0
        print("[warn] no usable FPS found; falling back to 30.0. "
              "Pass --fps to set it explicitly.")
    if args.fps and container_fps and abs(args.fps - container_fps) > 0.01:
        print(f"[info] overriding container FPS {container_fps:.4f} "
              f"-> {args.fps:.4f}")

    device = parse_device(args.device)

    print(f"[info] model      : {model_path}")
    print(f"[info] input      : {in_path}")
    print(f"[info] tracker    : {args.tracker}")
    print(f"[info] device     : {device}")
    print(f"[info] fps        : {fps:.4f}")
    print(f"[info] frames     : {total_frames if total_frames else 'unknown'}")
    if args.save_video:
        print(f"[info] video out  : {output_video}")
    if not args.no_csv:
        print(f"[info] csv out    : {output_csv}")

    # ------------------------------------------------------
    # Model + tracking stream
    # ------------------------------------------------------
    model = YOLO(str(model_path))

    results = model.track(
        source=str(in_path),
        tracker=args.tracker,
        stream=True,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=device,
        classes=args.classes,
        persist=True,
        verbose=False,
    )

    writer = None
    csv_file = None
    csv_writer = None

    if not args.no_csv:
        csv_file = open(output_csv, mode="w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "frame", "t_sec", "class_id", "class_name", "object_id",
            "x1", "y1", "x2", "y2",
            "cx", "cy",      # bbox centroid
            "bx", "by",      # bottom-centre: use this one for homography
            "conf",
        ])

    frame_number = 0
    n_dets = 0
    t_start = time.perf_counter()

    try:
        for r in results:
            img = r.orig_img
            draw = img.copy() if (args.save_video or args.show) else None

            if writer is None and args.save_video:
                h, w = img.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_video), fourcc, fps, (w, h))
                if not writer.isOpened():
                    sys.exit(f"[error] could not open video writer: {output_video}")

            t_sec = frame_number / fps

            if r.boxes is not None and len(r.boxes):
                for b in r.boxes:
                    x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
                    cls = int(b.cls[0])
                    class_name = model.names.get(cls, str(cls))
                    conf = float(b.conf[0]) if b.conf is not None else float("nan")

                    track_id = int(b.id[0]) if b.id is not None else -1

                    cx = (x1 + x2) / 2.0
                    cy = (y1 + y2) / 2.0
                    bx = cx
                    by = y2

                    n_dets += 1

                    if csv_writer is not None:
                        csv_writer.writerow([
                            frame_number, f"{t_sec:.4f}", cls, class_name, track_id,
                            f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}",
                            f"{cx:.2f}", f"{cy:.2f}",
                            f"{bx:.2f}", f"{by:.2f}",
                            f"{conf:.4f}",
                        ])

                    if draw is not None:
                        color = get_color(cls)
                        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)
                        cv2.rectangle(draw, (ix1, iy1), (ix2, iy2), color, 2)

                        label = f"{class_name} ID:{track_id}"
                        font = cv2.FONT_HERSHEY_SIMPLEX
                        font_scale = 0.7
                        thickness = 2
                        (tw, th), baseline = cv2.getTextSize(
                            label, font, font_scale, thickness)

                        lx1 = ix1
                        ly1 = max(0, iy1 - th - baseline - 6)
                        lx2 = ix1 + tw + 8
                        ly2 = iy1
                        cv2.rectangle(draw, (lx1, ly1), (lx2, ly2), color, -1)
                        cv2.putText(draw, label, (ix1 + 4, max(th, iy1 - 5)),
                                    font, font_scale, (255, 255, 255),
                                    thickness, cv2.LINE_AA)

            if writer is not None:
                writer.write(draw)

            if args.show:
                cv2.imshow("Tracking", draw)
                if cv2.waitKey(1) == 27:
                    print("[info] interrupted by user (ESC)")
                    break

            frame_number += 1

            if args.log_every and frame_number % args.log_every == 0:
                elapsed = time.perf_counter() - t_start
                rate = frame_number / elapsed if elapsed else 0.0
                if total_frames:
                    pct = 100.0 * frame_number / total_frames
                    print(f"[{frame_number}/{total_frames}] {pct:5.1f}% "
                          f"| {rate:.2f} FPS proc | {n_dets} dets")
                else:
                    print(f"[{frame_number}] {rate:.2f} FPS proc | {n_dets} dets")
                if csv_file is not None:
                    csv_file.flush()

    except KeyboardInterrupt:
        print("\n[info] interrupted (Ctrl-C) — flushing partial output")

    finally:
        if writer is not None:
            writer.release()
        if csv_file is not None:
            csv_file.close()
        if args.show:
            cv2.destroyAllWindows()

    # ------------------------------------------------------
    # Benchmark summary
    # ------------------------------------------------------
    elapsed = time.perf_counter() - t_start
    proc_fps = frame_number / elapsed if elapsed else 0.0
    video_secs = frame_number / fps if fps else 0.0

    print("\n" + "=" * 52)
    print(f"frames processed : {frame_number}")
    print(f"detections       : {n_dets}")
    print(f"wall time        : {elapsed:.1f} s")
    print(f"throughput       : {proc_fps:.2f} FPS")
    print(f"video duration   : {video_secs:.1f} s")
    if video_secs:
        print(f"realtime factor  : {video_secs / elapsed:.2f}x")
    if args.save_video:
        print(f"video saved      : {output_video}")
    if not args.no_csv:
        print(f"csv saved        : {output_csv}")
    print("=" * 52)


if __name__ == "__main__":
    main()