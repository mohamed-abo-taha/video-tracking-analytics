# video-tracking-analytics

A multi-stage video pipeline: detect (YOLOv8) -> track (ByteTrack) -> analytics (line counting,
trajectories, speed). It turns a video into an annotated MP4 with stable IDs and live counts, plus a
metrics JSON. See `PROJECT_SPEC.md` for scope and honest caveats.

![tracking demo](assets/demo.jpg)

*One frame: green detections, track IDs, blue trajectory trails, the yellow counting line, and a live-count HUD.*

## Setup
Python 3.12, PyTorch + CUDA, ultralytics, opencv. Extra deps:

    pip install -r requirements.txt

## Demo
Pedestrian clip into `data/`, then:

    python src/pipeline.py --video data/vtest.avi

Writes `outputs/annotated.mp4` and `outputs/annotated_metrics.json`.

Track vehicles instead of people (COCO car/motorcycle/bus/truck):

    python src/pipeline.py --video your.mp4 --classes 2 3 5 7

## Results
On the sample pedestrian clip (795 frames): **44 unique people tracked, 16 in / 4 out across the
counting line, ~47 px/s average speed** — one command produces the annotated video and
`outputs/annotated_metrics.json`.

## Status
Working end to end: detection, tracking, analytics, annotated video + metrics.
