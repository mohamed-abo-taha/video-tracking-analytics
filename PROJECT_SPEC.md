# Video tracking + analytics — project spec

## What this is
A multi-stage video pipeline that detects, tracks, and analyzes moving objects. It runs a pretrained
detector on every frame, links detections across time into stable tracks, then computes analytics on
top: line-crossing counts, per-object trajectories, and speed. Output is an annotated video plus a
metrics report.

## Why this project
- Video-native and genuinely multi-stage (detect -> track -> analyze), more complex than a
  single-model task.
- Reliable: detection and tracking are strong off the shelf, so the engineering lives in the
  pipeline, the analytics, and honest evaluation, not in a from-scratch model.
- Very demoable: an annotated tracking video with live counts.

## Pipeline
1. Detection: YOLOv8 per frame (COCO classes; default person).
2. Tracking: ByteTrack links detections across frames into persistent IDs.
3. Analytics: a counting line (each ID counted once, by direction), trajectory trails, and per-track
   speed (pixels/second; needs camera calibration for real-world units).
4. Output: annotated MP4 (boxes, IDs, trails, a live HUD) plus a metrics JSON.

## Honest framing
- Counts and speeds are only as good as the tracker; ID switches under occlusion cause miscounts,
  and speed stays in pixels/second until the camera is calibrated to ground distance.
- Demonstrated on a public pedestrian clip; the numbers describe that footage, not a benchmark.
- For quantitative tracking quality (MOTA / IDF1 / HOTA), plug in a labeled benchmark (MOT17).

## Build phases
1. Pipeline + demo video + annotated output and metrics. (current)
2. Tune classes / line / zones for the chosen domain.
3. Optional: quantitative tracking metrics on MOT17; a small dashboard.

## Decision log
- 2026-06-22: New standalone project. Multi-object tracking + analytics, the practical (reliable)
  route to a video pipeline. YOLOv8 detection + ByteTrack tracking (both pretrained), custom
  analytics layer. Demo on OpenCV's vtest.avi pedestrian clip.
