"""Analytics layer on top of object tracks: line counting, trajectories, speed.

These run on the per-frame (id, centroid) stream produced by the tracker. This is the custom part
of the pipeline — the detector and tracker are off the shelf; the counting/trajectory/speed logic
is here.
"""
import numpy as np
from collections import defaultdict, deque


class LineCounter:
    """Count track centroids crossing a line segment, by direction. Each ID counted at most once."""

    def __init__(self, p1, p2):
        self.p1 = np.array(p1, float)
        self.p2 = np.array(p2, float)
        self.prev = {}
        self.cross_pos = 0   # crossing from the negative side to the positive side
        self.cross_neg = 0
        self.counted = set()

    def _side(self, pt):
        d = self.p2 - self.p1
        v = np.array(pt, float) - self.p1
        return np.sign(d[0] * v[1] - d[1] * v[0])

    def _within(self, pt):
        # project onto the segment; only count crossings within its span (not the infinite line)
        d = self.p2 - self.p1
        l2 = float(d.dot(d))
        if l2 == 0:
            return True
        t = (np.array(pt, float) - self.p1).dot(d) / l2
        return -0.05 <= t <= 1.05

    def update(self, tid, centroid):
        s = self._side(centroid)
        if tid in self.prev and tid not in self.counted:
            ps = self.prev[tid]
            if ps != 0 and s != 0 and s != ps and self._within(centroid):
                if s > 0:
                    self.cross_pos += 1
                else:
                    self.cross_neg += 1
                self.counted.add(tid)
        self.prev[tid] = s


class Trajectories:
    """Rolling centroid history per track, for drawing trails."""

    def __init__(self, maxlen=32):
        self.tracks = defaultdict(lambda: deque(maxlen=maxlen))

    def update(self, tid, centroid):
        self.tracks[tid].append((int(centroid[0]), int(centroid[1])))

    def points(self, tid):
        return list(self.tracks[tid])
