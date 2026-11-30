"""One-object entry point: frames in, tracks and alarm levels out.

    pipe = Pipeline(cameras)                     # list of dronetrack.Camera, one or more
    for cam_id, t, frame in stream:              # any order of cameras, timestamps in seconds
        pipe.process(cam_id, t, frame)           # BGR or grey image at the camera's native size
        for obj in pipe.objects(t):              # current tracks with their alarm level
            ...

Everything else in the package (detector, tracker, classifier, physics rules) is wired up here with the
settings all published numbers use. Use the parts directly if you need something different.
"""
from __future__ import annotations
import numpy as np
import cv2

from .camera import Camera
from .camdet import CameraDetector, rois_for
from .presets import make_tracker
from .alarm import AlarmManager


class Pipeline:
    def __init__(self, cameras: list[Camera], process_width: float = 480.0, preset: str = 'default',
                 alarms: bool = True, moving_camera: bool = False, auto_night: bool = False, hires: bool | None = None,
                 tentative: bool = False, auto_moving: bool | str | None = None, sway: bool | None = None,
                 cnn_path: str | None = None, cnn_score_map: str | None = None, classifiers: str | None = None,
                 **tracker_overrides):
        """cameras: calibrated cameras (intrinsics K, rotation R, position C, size, optional distortion).
        process_width: width the detector works at; 480 px is what the CNN was trained for.
        auto_moving: None (default) = switch a camera to the moving-camera mode by itself when it measures sustained
        image motion if this is a single-camera pipeline; with several calibrated cameras only report it
        (camera_modes()[id]['moving_suspect']: the camera moved, its calibration is suspect). True / 'report' / False
        to force.
        sway: None (default) = on for calibrated multi-camera sites: each camera's pointing is measured against a
        reference view recorded in its first second, at rest (egomotion.PointingCompensator), and while the camera's
        motion probe reports sustained motion every detection is mapped back into the calibrated view, so a swaying
        mast does not move the 3D picture; the detector then also aligns consecutive frames. A still camera is
        untouched.
        cnn_path: an ONNX candidate CNN to use instead of the shipped one (e.g. one fine-tuned with dronetrack.train).
        classifiers: a .pkl from dronetrack.train.train_classifier to use instead of the shipped track classifiers.
        cnn_score_map: .npz with xs, ys: a monotone map from cnn_path's score to the shipped CNN's score, applied to the
        score passed to the tracker and track classifier (which were fitted to the shipped CNN); keep decisions use
        the raw score.
        tentative: objects() also lists young tracks that are not confirmed yet but were detected in at least 4 of
        their camera's last 6 frames with a mean CNN score of at least 0.5 (level 'tentative'). Display only: the
        tracker, the alarm evidence and the levels of confirmed tracks are not changed by it.
        hires: also propose candidates from full-resolution pooled maps, with a zoomed CNN look (experimental, off
        by default; see docs/limits.md). Finds targets of a few pixels that the 480 px image averages away.
        alarms: also run the track classifier and physics rules (alarm levels).
        auto_night: switch each camera to frame averaging and the night-trained CNN when its image gets noisy
        (off by default: not yet validated on real night footage with drones, see docs/limits.md)."""
        self.cams = {c.id: c for c in cameras}
        self.tentative = tentative; self._frame_t = {c.id: [] for c in cameras}
        self.sway = (len(cameras) > 1) if sway is None else bool(sway); self._comp = {}
        self._point = {}        # single moving camera: cumulative image shift (full-res px) since the first frame
        self._sky_set, self._sky_off, self._modes_remote = set(), set(), {}
        self.point_chain = False  # experimental, off: helped a hand-held helicopter clip, hurt a jittery drone clip
        self.tracker = make_tracker(cameras, preset, **tracker_overrides)
        am = auto_moving if auto_moving is not None else (True if len(cameras) == 1 else 'report')
        self.detectors = {c.id: CameraDetector(process_width / c.w, cnn_path, moving_camera=moving_camera,
                                                       auto_night=auto_night, hires=hires, auto_moving=am) for c in cameras}
        if cnn_score_map is not None:
            Z = np.load(cnn_score_map)
            for d_ in self.detectors.values():
                d_.score_map = (Z['xs'], Z['ys'])
        if alarms and classifiers is not None:
            from .train import load_classifiers
            self.alarm = AlarmManager(self.tracker, models=None, **load_classifiers(classifiers))
        else:
            self.alarm = AlarmManager(self.tracker) if alarms else None
        self._levels = {}
        self._t = None
        self._alarm_t = -np.inf

    @classmethod
    def single_camera(cls, width: int, height: int, hfov_deg: float = 60.0, **kw) -> 'Pipeline':
        """For one uncalibrated camera: a pinhole guess from the field of view. Tracks are directions only
        (no distance, height or speed in metres); alarm levels still work."""
        f = 0.5 * width / np.tan(np.radians(hfov_deg) / 2)
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        R = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])          # looking north, horizon in the middle
        return cls([Camera(0, K, R, np.array([0.0, 0.0, 1.5]), width, height)], **kw)

    def process(self, cam_id, t: float, frame: np.ndarray):
        """Feed one frame. Returns this frame's detections: (points in pixels, drone scores)."""
        rois = rois_for(self.tracker, self.cams[cam_id])
        out = self.camera_side(cam_id, t, frame, rois)
        self.fuse(cam_id, t, out)
        return out['pts'], out['scores']

    def camera_side(self, cam_id, t: float, frame: np.ndarray, rois) -> dict:
        """Everything that needs this camera's pixels: detector, sway compensation, skyline, frame rate. Takes the
        tracker's search areas (rois_for) and returns a small dict for fuse(). Runs in a camera's own process with
        dronetrack.runner; process() simply calls camera_side() then fuse()."""
        cam = self.cams[cam_id]
        grey = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        det = self.detectors[cam_id]
        out = dict(skyline=None, skyline_off=None)
        if self.alarm is not None and cam_id not in self._sky_set:
            from .views import skyline
            out['skyline'] = skyline(grey); self._sky_set.add(cam_id)   # where the sky ends in this view (grass rule)
        comp = None
        if self.sway:
            from .egomotion import PointingCompensator
            comp = self._comp.get(cam_id)
            if comp is None:
                comp = self._comp[cam_id] = PointingCompensator(cam, grey)
            else:
                comp.update(grey)
            # map only while the detector's own motion probe (RANSAC on sparse flow, blind to drifting cloud) says the
            # camera really moves: on a still camera over a cloudy sky the reference match wanders by a pixel or so
            swaying = comp.ref is not None and getattr(det, 'moving_suspect', False) and float(np.hypot(*comp.shift)) >= 0.5
            if getattr(det, 'moving_suspect', False) and not det.moving:
                det._engage_moving()                            # align consecutive frames while the mast swings
            elif det.moving and getattr(det, 'report_only', False) and not getattr(det, 'moving_suspect', False):
                det._disengage_moving()
            if not swaying:
                comp = None
        acc0 = self._point.get(cam_id)
        if acc0 is not None and acc0.any() and rois:
            rois = [(float(r[0] + acc0[0]), float(r[1] + acc0[1]), *r[2:]) for r in rois]
        if comp is not None and rois:
            c2 = comp.from_reference(np.array([[r[0], r[1]] for r in rois]))
            rois = [(float(c2[k, 0]), float(c2[k, 1]), *r[2:]) for k, r in enumerate(rois)]
        pts, scores, _ = det(grey, rois)
        if self.alarm is not None:                              # a skyline commissioned on a still camera is wrong
            mv = bool(getattr(det, 'moving', False))           # while it moves; when it is still again, measure anew
            if mv:
                if cam_id not in self._sky_off:
                    self._sky_off.add(cam_id); out['skyline_off'] = True
            elif cam_id in self._sky_off:
                from .views import skyline
                self._sky_off.discard(cam_id); out['skyline_off'] = False; out['skyline'] = skyline(grey)
        attrs = getattr(det, 'last_attrs', None)
        und = cam.undistort(pts) if len(pts) else pts
        if len(self.cams) == 1 and not self.sway and getattr(self, 'point_chain', False):
            acc = self._point.setdefault(cam_id, np.zeros(2))
            # the motion probe's RANSAC shift (robust to the target itself and to clutter), only while moving
            d = getattr(det, 'last_shift_vec', None) if getattr(det, 'moving', False) else None
            if d is not None and float(np.hypot(*d)) >= 0.25:    # pointing chain: content shift since frame 1
                acc += np.asarray(d, float) / det.s
            if len(und) and acc.any():
                und = und - acc                                   # into the first frame's pointing
        if comp is not None and len(und):
            und = comp.to_reference(und)                        # into the calibrated pointing
        ft = self._frame_t.setdefault(cam_id, []); ft.append(t - cam.time_offset)
        if len(ft) > 6: ft.pop(0)
        if len(ft) == 6 and hasattr(det, 'set_fps'):
            dtm = float(np.median(np.diff(ft)))
            if dtm > 0 and (det.fps is None or abs(1.0 / dtm - det.fps) > 0.2 * det.fps):
                det.set_fps(1.0 / dtm)
        out.update(pts=pts, scores=scores, und=und,
                   attrs=attrs if attrs is not None and len(attrs) == len(pts) else None,
                   point=None if acc0 is None else self._point.get(cam_id, acc0).copy(),
                   frame_t=list(ft), mode=dict(moving=bool(getattr(det, 'moving', False)),
                                               shift_px=float(getattr(det, 'last_shift_px', 0.0)),
                                               moving_suspect=bool(getattr(det, 'moving_suspect', False)),
                                               fps=getattr(det, 'fps', None), rate_ok=bool(getattr(det, 'rate_ok', True)),
                                               hires=bool(getattr(det, 'hires', False))))
        return out

    def fuse(self, cam_id, t: float, out: dict):
        """The shared half: skyline bookkeeping, tracker update and the alarm clock, from camera_side()'s dict."""
        cam = self.cams[cam_id]
        if self.alarm is not None:
            if out.get('skyline_off') is True:
                self.alarm.skyline_off.add(cam_id)
            elif out.get('skyline_off') is False:
                self.alarm.skyline_off.discard(cam_id)
            if out.get('skyline') is not None:
                self.alarm.skyline[cam_id] = out['skyline']
        if out.get('point') is not None:
            self._point[cam_id] = out['point']
        self._frame_t[cam_id] = list(out.get('frame_t', self._frame_t.get(cam_id, [])))
        self._modes_remote[cam_id] = out.get('mode')
        self.tracker.update(cam_id, t - cam.time_offset, out['und'], out['scores'], out['attrs'])
        self._t = t
        self._update_alarm(t)

    def _update_alarm(self, t):
        # Alarm evidence is collected on a fixed clock (one window per win_stride_s), never driven by how often
        # the caller asks for objects(): polling rate must not change when an alarm fires.
        if self.alarm is None or t is None or t - self._alarm_t < self.alarm.cfg.win_stride_s - 1e-9:
            return
        self._alarm_t = t
        for a in self.alarm.update(t):
            self._levels[a['id']] = a

    def objects(self, t: float | None = None) -> list[dict]:
        """Current confirmed tracks. Each dict has id, pos (m), speed_mps, altitude_m, pos_sigma_m,
        range_observable (False = direction only), per_camera pixels and distances, and 'level':
        unconfirmed_object / flying_object / WATCH / possible_drone / DRONE (DRONE_single with one camera),
        or a nuisance label (ground_object, thrown_object, balloon_object, landed_object, background_clutter,
        fast_aircraft). Also 'why' (plain-language reason), 'evidence' (summed log-odds S: WATCH at ln 9, alarm
        at ln 99), 'drone_probability' (whole-track classifier) and 'nuisance' (physics label or None)."""
        t = self._t if t is None else t
        # objects() only reads: the alarm clock is advanced by process(), so asking more or less often, or with a
        # later t, does not change when an alarm fires
        live = {o['id'] for o in self.tracker.outputs()}
        for k in [k for k in self._levels if k not in live]:
            del self._levels[k]
        out = []
        for o in self.tracker.outputs():
            a = self._levels.get(o['id'], {})
            lo = a.get('logodds')
            out.append(dict(o, level=a.get('tier'), why=a.get('why', ''), evidence=a.get('sprt'),
                            drone_probability=None if lo is None else float(1 / (1 + np.exp(-lo))),
                            nuisance=a.get('nuisance'), operator=a.get('operator')))
        if self.tentative:
            out += self._tentative()
        if any(a.any() for a in self._point.values()):          # back from the first frame's pointing to the image now
            for o in out:
                pc = {}
                for cid, v in o.get('per_camera', {}).items():
                    acc = self._point.get(cid)
                    if acc is not None and v.get('pixel') is not None:
                        v = dict(v, pixel=[float(v['pixel'][0] + acc[0]), float(v['pixel'][1] + acc[1])])
                    pc[cid] = v
                o['per_camera'] = pc
        return out

    def _tentative(self) -> list[dict]:
        """2D tracklets not (yet) feeding a confirmed track, detected in >= 4 of their camera's last 6 frames with a
        mean CNN score >= 0.5. Direction only; the pixel is the last detection (undistorted)."""
        res = []
        for cid, tls in self.tracker.tracklets.items():
            ft = self._frame_t.get(cid, [])
            if len(ft) < 6:
                continue
            for tl in tls:
                if tl.owner is not None:
                    continue
                recent = [r for r in tl.hist if r[0] >= ft[0] - 1e-6]
                if len(recent) >= 4 and float(np.mean([r[3] for r in recent])) >= 0.5:
                    u, v = float(recent[-1][1]), float(recent[-1][2])
                    res.append(dict(id=int(tl.id), pos=None, vel=None, range_observable=False, multi_view=False,
                                    seen_by=[cid], per_camera={cid: dict(pixel=[u, v], distance_m=None, in_view=True)},
                                    level='tentative', why=f'seen in {len(recent)} of the last 6 frames, not confirmed yet',
                                    evidence=None, drone_probability=None, nuisance=None, operator=None))
        return res

    def camera_modes(self) -> dict:
        """Per camera: whether the moving-camera mode is on (auto-detected or forced), the latest measured image
        shift (processing px/frame) and whether the high-resolution front end is on."""
        return {cid: dict(moving=bool(getattr(d, 'moving', False)), shift_px=round(float(getattr(d, 'last_shift_px', 0.0)), 2),
                          hires=bool(getattr(d, 'hires', False)),
                          moving_suspect=bool(getattr(d, 'moving_suspect', False)),
                          sway_px=round(float(np.hypot(*self._comp[cid].shift)), 1) if cid in self._comp else None,
                          needs_recalibration=bool(self._comp[cid].needs_recalibration) if cid in self._comp else False,
                          fps=None if getattr(d, 'fps', None) is None else round(d.fps, 1),
                          rate_ok=bool(getattr(d, 'rate_ok', True)))
                for cid, d in self.detectors.items()}

    def feedback(self, track_id: int, label: str, t: float | None = None, note: str = '') -> None:
        """Human in the loop: the operator says 'drone', 'not_drone', or 'clear' (undo) for a track.
        See AlarmManager.operator_feedback for what each does. Decisions are kept in ``feedback_log``."""
        if self.alarm is None:
            raise RuntimeError('feedback needs the alarm stage (Pipeline with models)')
        t = self._t if t is None else t
        self.alarm.operator_feedback(track_id, label, t, note)
        base = self.alarm._base_alerts.get(track_id)
        if base is not None:          # every decision, including undo, is visible without another frame
            self._levels[track_id] = self.alarm._apply_operator(dict(base), t)

    @property
    def feedback_log(self) -> list:
        return [] if self.alarm is None else self.alarm.feedback_log
