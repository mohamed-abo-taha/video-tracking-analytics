"""Multi-object tracking + analytics pipeline.

Detection (YOLOv8) -> tracking (ByteTrack) -> analytics (line counting, trajectories, speed).
Produces an annotated MP4 and a metrics JSON.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))
from analytics import LineCounter, Trajectories   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--out', default='outputs/annotated.mp4')
    ap.add_argument('--weights', default='yolov8n.pt')
    ap.add_argument('--classes', type=int, nargs='*', default=[0], help='COCO class ids (0=person)')
    ap.add_argument('--conf', type=float, default=0.3)
    ap.add_argument('--device', default='0')
    ap.add_argument('--line', default='v', choices=['v', 'h'], help='counting line: vertical/horizontal')
    ap.add_argument('--max-frames', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()

    line = ((W // 2, 0), (W // 2, H)) if args.line == 'v' else ((0, H // 2), (W, H // 2))
    counter = LineCounter(*line)
    trails = Trajectories(maxlen=32)

    model = YOLO(args.weights)
    names = model.names
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

    unique_ids, per_class = set(), defaultdict(set)
    speeds, last_pt = defaultdict(list), {}
    n = 0

    for r in model.track(source=args.video, stream=True, classes=args.classes, conf=args.conf,
                         device=args.device, tracker='bytetrack.yaml', verbose=False):
        frame = r.orig_img.copy()
        cv2.line(frame, line[0], line[1], (0, 255, 255), 2)
        b = r.boxes
        if b is not None and b.id is not None:
            xyxy = b.xyxy.cpu().numpy()
            ids = b.id.int().cpu().numpy()
            cls = b.cls.int().cpu().numpy()
            for (x1, y1, x2, y2), tid, c in zip(xyxy, ids, cls):
                tid, c = int(tid), int(c)
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                unique_ids.add(tid)
                per_class[names[c]].add(tid)
                counter.update(tid, (cx, cy))
                trails.update(tid, (cx, cy))
                if tid in last_pt:
                    speeds[tid].append(float(np.hypot(cx - last_pt[tid][0], cy - last_pt[tid][1]) * fps))
                last_pt[tid] = (cx, cy)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 2)
                cv2.putText(frame, f'{names[c]} {tid}', (int(x1), int(y1) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
                pts = trails.points(tid)
                for i in range(1, len(pts)):
                    cv2.line(frame, pts[i - 1], pts[i], (255, 128, 0), 2)
        cv2.putText(frame, f'in {counter.cross_pos}  out {counter.cross_neg}  unique {len(unique_ids)}',
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        writer.write(frame)
        n += 1
        if args.max_frames and n >= args.max_frames:
            break
    writer.release()

    metrics = {
        'frames': n,
        'fps': round(float(fps), 1),
        'unique_tracks': len(unique_ids),
        'per_class_unique': {k: len(v) for k, v in sorted(per_class.items())},
        'line_crossings': {'in': counter.cross_pos, 'out': counter.cross_neg},
        'avg_track_speed_px_s': round(float(np.mean([np.mean(s) for s in speeds.values() if s])), 1)
        if any(speeds.values()) else 0.0,
    }
    mpath = os.path.splitext(args.out)[0] + '_metrics.json'
    with open(mpath, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print('wrote', args.out, 'and', mpath)


if __name__ == '__main__':
    main()
