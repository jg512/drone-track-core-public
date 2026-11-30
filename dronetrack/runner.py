"""Run a multi-camera Pipeline with one process per camera (for a 4-core computer such as a Raspberry Pi 4).

Each camera process owns its capture and everything that needs pixels (Pipeline.camera_side: detector, sway
compensation, skyline, frame rate). The parent process keeps the shared part (Pipeline.fuse: tracker, alarms) and
sends each camera the tracker's current search areas. Only small dicts cross process boundaries, never frames.

    from dronetrack.runner import MultiProcessRunner
    with MultiProcessRunner(cameras, sources={0: 'cam0.mp4', 1: 'rtsp://...'}, pipeline_kwargs=dict(ground_z=0)) as r:
        for t, cam_id in r.replay(times):          # recorded clip: results identical to Pipeline.process
            objs = r.pipeline.objects(t)
        # or, live: r.live(seconds) - frames timestamped at capture, bounded queues, oldest result dropped
        #           when the fusion side falls behind (counted in r.dropped), never blocking a camera

Replay is lock-step: every frame waits for the previous one to be fused, so the search areas are exactly the
in-process ones and the results are identical (what the tests check). It shows that the split is correct, not the
speed-up; live mode gives the speed-up, with search areas at most one fusion step old.
"""
from __future__ import annotations
import multiprocessing as mp
import queue
import time
from collections import deque

import numpy as np

from .pipeline import Pipeline
from .camdet import rois_for


def _worker(cam_id, cameras, kw, source, inbox, outbox, live, qmax, stats, fps=None, ready=None):
    import cv2
    cv2.setNumThreads(1)
    pipe = Pipeline(cameras, **kw)
    cap = cv2.VideoCapture(source) if isinstance(source, str) else source
    if ready is not None:
        ready.set()                                    # the process is up: startup no longer counts against live_run
    # a recorded file in live mode is played at its own frame rate, like a camera
    period = 1.0 / cap.get(cv2.CAP_PROP_FPS) if live and isinstance(source, str) and '://' not in source and cap.get(cv2.CAP_PROP_FPS) > 0 else 0.0
    rois = []
    t0 = time.monotonic(); n = 0
    try:
        while True:
            if live:
                while True:                                # latest search areas win, never wait for them
                    try:
                        msg = inbox.get_nowait()
                    except queue.Empty:
                        break
                    if msg is None:
                        return
                    rois = msg
                if period:
                    wait = t0 + n * period - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                ok, frame = cap.read(); n += 1
                if not ok:
                    outbox.put(('eof', cam_id, None, None)); return
                if fps and period and (n - 1) % max(int(round(1.0 / (period * fps))), 1):
                    continue                               # feed the detector at `fps` (the rest are decoded, not used)
                t = time.monotonic() - t0                  # timestamped at capture
                out = pipe.camera_side(cam_id, t, frame, rois)
                item = ('det', cam_id, t, out)
                try:
                    outbox.put_nowait(item)
                except queue.Full:                         # fusion is behind: drop the oldest result, keep the newest
                    try:
                        outbox.get_nowait(); stats[cam_id] += 1
                    except queue.Empty:
                        pass
                    try:
                        outbox.put_nowait(item)
                    except queue.Full:
                        stats[cam_id] += 1
            else:
                msg = inbox.get()
                if msg is None:
                    return
                t, rois = msg
                ok, frame = cap.read()
                if not ok:
                    outbox.put(('eof', cam_id, t, None)); continue
                outbox.put(('det', cam_id, t, pipe.camera_side(cam_id, t, frame, rois)))
    finally:
        if hasattr(cap, 'release'):
            cap.release()


def _wait_ready(events, timeout: float) -> bool:
    """Wait until every camera worker has built its pipeline. False if ``timeout`` runs out first."""
    deadline = time.monotonic() + timeout
    return all(ev.wait(max(0.0, deadline - time.monotonic())) for ev in events)


class MultiProcessRunner:
    def __init__(self, cameras, sources: dict, pipeline_kwargs: dict | None = None, live: bool = False,
                 queue_len: int = 4, start_method: str = 'spawn', fps: float | None = None):
        self.cameras = list(cameras); self.kw = dict(pipeline_kwargs or {}); self.live = live
        self.pipeline = Pipeline(self.cameras, **self.kw)          # the shared half runs here
        ctx = mp.get_context(start_method)
        self._stats = ctx.Manager().dict({c.id: 0 for c in self.cameras})
        self._in, self._out, self._procs, self._ready = {}, {}, {}, {}
        for c in self.cameras:
            self._in[c.id] = ctx.Queue(maxsize=queue_len if live else 0)
            self._out[c.id] = ctx.Queue(maxsize=queue_len if live else 0)
            self._ready[c.id] = ctx.Event()
            p = ctx.Process(target=_worker, args=(c.id, self.cameras, self.kw, sources[c.id], self._in[c.id],
                                                   self._out[c.id], live, queue_len, self._stats, fps,
                                                   self._ready[c.id]), daemon=True)
            p.start(); self._procs[c.id] = p

    @property
    def dropped(self) -> dict:
        """Results dropped per camera because the fusion side was behind (live mode)."""
        return dict(self._stats)

    def replay(self, times: dict):
        """times: {cam_id: [t, ...]} the recorded frame times. Feeds frames in time order, lock-step; yields (t, cam_id)
        after each frame is fused."""
        for t, cid in sorted((t, cid) for cid, ts in times.items() for t in ts):
            self._in[cid].put((t, rois_for(self.pipeline.tracker, self.pipeline.cams[cid])))
            kind, _, _, out = self._out[cid].get()
            if kind == 'det':
                self.pipeline.fuse(cid, t, out)
            yield t, cid

    def live_run(self, seconds: float, on_step=None, startup_timeout: float = 10.0):
        """Fuse whatever the cameras deliver for `seconds`, in arrival order per camera and time order across them
        (a short reorder window of one result per camera); sends fresh search areas back after each fusion.
        Waits up to `startup_timeout` for the camera processes to build their pipelines before the window starts,
        so a slow start (a loaded computer, a cold model load) does not eat the run."""
        _wait_ready(self._ready.values(), startup_timeout)
        end = time.monotonic() + seconds; pending = {}; done = set()
        while time.monotonic() < end and len(done) < len(self.cameras):
            for cid in self._out:
                if cid in pending or cid in done:
                    continue
                try:
                    item = self._out[cid].get(timeout=0.005)
                except queue.Empty:
                    continue
                if item[0] == 'eof':
                    done.add(cid)
                else:
                    pending[cid] = item
            if not pending:
                continue
            cid = min(pending, key=lambda k: pending[k][2])
            _, _, t, out = pending.pop(cid)
            self.pipeline.fuse(cid, t, out)
            for c in self.cameras:
                try:
                    self._in[c.id].put_nowait(rois_for(self.pipeline.tracker, self.pipeline.cams[c.id]))
                except queue.Full:
                    pass
            if on_step is not None:
                on_step(t, cid)

    def close(self):
        for q in self._in.values():
            try:
                q.put_nowait(None)
            except queue.Full:
                pass
        for p in self._procs.values():
            p.join(timeout=5)
            if p.is_alive():
                p.terminate(); p.join(timeout=2)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
