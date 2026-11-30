"""Alarm levels on top of the multi-view tracker.

Tiers per confirmed track:
  'unconfirmed_object'  single-view (range unknown): bearing-only warning, never a drone alarm by geometry
  'flying_object'       3D-localised by >= 2 cameras and passes physical gates (altitude, speed)
  'WATCH'               sequential evidence S >= ln 9 (silent level)
  'possible_drone'      S >= ln 99 (every 0.5 s the latest 1 s window of each view is classified, per-view
                        log-odds AVERAGED, clipped to +-4, weighted 0.5, accumulated; floor -ln 99, cap 3 ln 99)
                        and the whole-track classifier does not veto (p >= 0.5)
  'DRONE'               possible_drone AND whole-track log-odds >= thr_single (p >= 0.953), 3D track
  'DRONE_single'        the same with one camera (no 3D position)
  'dismissed'           operator said "not a drone" (see operator_feedback)
Geometry only says "flying object"; the classifier (appearance + motion + trajectory features per view)
is what says "drone". Per-view log-odds are AVERAGED (views of one object are not independent evidence).
"""
import math


def _proba1(clf, x):
    """P(class 1) for one feature row: the same numbers as clf.predict_proba(x[None])[0, 1] for a fitted
    HistGradientBoostingClassifier (binary), without sklearn's per-call input validation, which costs about as much as
    the trees themselves. Any other model goes through predict_proba."""
    preds = getattr(clf, '_predictors', None)
    if preds is None or getattr(clf, 'n_trees_per_iteration_', 0) != 1 or getattr(clf, '_in_fit', False):
        return float(clf.predict_proba(x[None])[0, 1])
    X = np.ascontiguousarray(np.asarray(x, dtype=np.float64)[None])
    raw = np.zeros((1, 1), dtype=clf._baseline_prediction.dtype, order='F') + clf._baseline_prediction
    clf._predict_iterations(X, preds, raw, False, 1)
    return float(clf._loss.predict_proba(raw)[0, 1])
from dataclasses import dataclass
import numpy as np
from .nuisance import NuisanceClassifier
from .features import features as track_features


@dataclass
class AlarmConfig:
    min_obs: int = 20            # observations per view before the classifier is consulted
    thr_logodds: float = 1.5     # legacy (no window classifier): view-averaged log-odds for DRONE
    thr_single: float = 3.0      # whole-track log-odds for DRONE / DRONE_single (p ~ 0.953)
    hold_s: float = 1.0          # evidence must persist this long
    alt_min: float = 2.0         # m above ground plane (z) -> removes walkers/cars (needs z-up world)
    speed_max: float = 45.0      # m/s; faster objects are aircraft
    ref_width: float = 480.0     # pixel scale the classifier was trained at
    fps_ref: float = 30.0
    win_s: float = 1.0           # sequential evidence: window length
    win_stride_s: float = 0.5    # and evaluation period
    sprt_a: float = 4.595        # ln 99
    watch_a: float = 2.197       # ln 9: silent WATCH level (far drones collect evidence slowly; visual cue only)
    s_cap: float = 13.79         # 3 x ln 99: evidence cannot grow without bound
    op_quiet_s: float = 10.0     # after "not a drone": no re-alarm for at least this long
    op_realarm_a: float = 4.595  # ...and only once NEW evidence since the decision reaches ln 99
    weight_views_by_size: bool = False   # window evidence: weighted mean of the views by apparent size, not the plain mean
    size_w0: float = 3.0         # px at ref_width: weight 0 at the 3 px dot the docs call too small to tell a drone from a bird
    size_w1: float = 7.5         # px: weight 1 from the far/medium border of Halmstad (0.4 m drone at 60 m, 24 deg lens)


class AlarmManager:
    def __init__(self, tracker, clf=None, feature_fn=None, cfg=None, win_clf=None, models='default'):
        """models='default' loads the shipped classifiers (whole-track + 1 s window). Pass models=None and
        clf / win_clf explicitly to use your own."""
        if models == 'default' and clf is None:
            import pickle
            from pathlib import Path
            M = pickle.load(open(Path(__file__).resolve().parent / 'models' / 'track_classifiers.pkl', 'rb'))
            clf, win_clf = M['whole'], M['window']
            if M.get('features') == 'v3' and feature_fn is None:
                from .features import features_v3
                feature_fn = features_v3
        self.trk = tracker; self.clf = clf; self.feature_fn = feature_fn or track_features; self.cfg = cfg or AlarmConfig()
        self.ctx_s = 3.0 if getattr(self.feature_fn, '__name__', '') == 'features_v3' else None   # v3: 3 s context window
        self.win_clf = win_clf
        self.state = {}                           # track id -> dict(above_since, tier)
        self.single_camera = len(tracker.cams) == 1
        self.skyline = {}             # cam id -> per-column row where the sky ends (set at commissioning)
        self.skyline_off = set()      # cameras whose commissioned skyline does not hold right now (camera moving)
        self.cam_motion = {}          # cam id -> current image motion (px/frame at 480 px width), set by the runtime
        self.ego_guard = 2.0          # cameras moving faster than this give no drone evidence (motion features unreliable)
        self.nuis = NuisanceClassifier(ground_z=getattr(tracker.cfg, 'ground_z', 0.0))
        self._facts = {}              # track id -> (whole-track features, n samples, cam id) of its longest view
        self.operator = {}            # track id -> dict(label, t, S0): human-in-the-loop decisions
        self.feedback_log = []        # every operator decision with the evidence and features at that moment
        self._base_alerts = {}         # latest model result before an operator changes the displayed level

    # ---------------------------------------------------------------- human in the loop
    def operator_feedback(self, track_id, label, t, note=''):
        """Record an operator decision about a track: 'drone', 'not_drone' or 'clear' (undo).

        'drone'     the track is shown as DRONE (DRONE_single with one camera) from now on, whatever the models say;
                    the reason says the operator confirmed it.
        'not_drone' the track is shown as 'dismissed' (quiet). It comes back only after at least op_quiet_s
                    (10 s) AND once NEW evidence collected after the decision reaches 99:1 (counted from zero, the
                    same bar as the first alarm), so a dismissal cannot hide a drone that keeps behaving like one;
                    the reason then says "re-alarm after operator dismissal".
        Every decision goes into ``feedback_log`` with the track's features, for review and retraining."""
        if label not in ('drone', 'not_drone', 'clear'):
            raise ValueError("label must be 'drone', 'not_drone' or 'clear'")
        st = self.state.get(track_id, {})
        f = self._facts.get(track_id)
        self.feedback_log.append(dict(t=float(t), track_id=int(track_id), label=label, note=note,
                                      level=st.get('tier'), evidence=st.get('S'),
                                      features=None if f is None else [float(v) for v in f[0]],
                                      camera=None if f is None else f[2]))
        if label == 'clear':
            self.operator.pop(track_id, None)
        else:
            self.operator[track_id] = dict(label=label, t=float(t), Snew=0.0)

    def _apply_operator(self, a, t):
        self._base_alerts[a['id']] = dict(a)
        op = self.operator.get(a['id'])
        if op is None:
            return a
        geo3d = a.get('pos') is not None
        if op['label'] == 'drone':
            a['tier'] = 'DRONE' if geo3d else 'DRONE_single'
            a['why'] = f"operator confirmed drone at {op['t']:.1f} s; " + (a.get('why') or '')
        else:
            gained = op.get('Snew', 0.0)
            if (gained >= self.cfg.op_realarm_a and t - op['t'] >= self.cfg.op_quiet_s
                    and a['tier'] in ('possible_drone', 'DRONE', 'DRONE_single')):
                a['why'] = (f"re-alarm after operator dismissal at {op['t']:.1f} s: new evidence "
                            f"{np.exp(min(gained, 6.9)):.0f}:1 since then; " + (a.get('why') or ''))
            else:
                a['tier'] = 'dismissed'
                a['why'] = (f"operator: not a drone ({op['t']:.1f} s); comes back only after {self.cfg.op_quiet_s:.0f} s "
                            f"and if new evidence reaches 99:1 "
                            f"(now {np.exp(max(min(gained, 6.9), -6.9)):.2g}:1)")
        a['operator'] = op['label']
        return a

    def _view_logodds(self, tr, clf=None, last_s=None, now=None, sizes=None):
        """Log-odds per camera view: of the whole view history, or of its last ``last_s`` seconds (a window).
        now: for windows, the time of this evaluation. A view with no observation since the previous evaluation
        (win_stride_s old or older) is left out: its last window was already counted, and a camera that has lost
        the object must not keep adding the same second to the evidence.
        sizes: a list that receives, per returned view, the median larger blob side in px at ref_width."""
        c = self.cfg
        clf = clf or self.clf
        out = []
        if clf is None:
            return out
        for cid, vh in tr.__dict__.get('view_hist', {}).items():
            ctx_d = None
            if last_s is not None and now is not None and vh and now - vh[-1][0] >= c.win_stride_s:
                continue
            if last_s is not None and self.ctx_s is not None:      # v3 features: also the longer context ending now
                cv = [h for h in vh if h[0] >= vh[-1][0] - self.ctx_s]
                ctx_d = self._hist_dict(cv, cid)
            if last_s is not None:
                vh = [h for h in vh if h[0] >= vh[-1][0] - last_s]
            if len(vh) < (c.min_obs if last_s is None else 2):     # windows: counted after resampling to fps_ref
                continue
            d = self._hist_dict(vh, cid)
            if len(d['f']) < c.min_obs:
                continue
            x = self.feature_fn(d, ctx_d) if self.ctx_s is not None else self.feature_fn(d)
            p = _proba1(clf, x)
            p = min(max(p, 1e-4), 1 - 1e-4)
            out.append(math.log(p / (1 - p)))
            if sizes is not None:
                sizes.append(float(np.median(np.asarray(d['a'], float)[:, 1:3].max(1))))
            if last_s is None and len(d['f']) >= self._facts.get(tr.id, (None, 0, None))[1]:
                self._facts[tr.id] = (x, len(d['f']), cid)        # features of the longest view, for explanations
        return out

    def _explain(self, tr, tier, st, Lm, n_views, geo3d):
        """Plain-language reason for a classifier-driven level: the evidence, the whole-track score, and the
        measured facts behind them (what an operator can check on screen)."""
        parts = []
        S = st.get('S')
        if S is not None:
            n_win = st.get('n_win', 0)
            odds = lambda v: f'{math.exp(v):.0f}' if v < math.log(1000) else 'over 1000'
            parts.append(f'drone evidence {odds(S)}:1 after {0.5 * n_win:.0f} s' if S >= 0
                         else f'evidence against a drone 1:{odds(-S)}')
        if Lm is not None:
            parts.append(f'whole-track drone probability {1 / (1 + math.exp(-Lm)):.2f} ({n_views} camera view{"s" if n_views != 1 else ""})')
        if geo3d:
            m_, _ = tr.estimate()
            gz = getattr(self.trk.cfg, 'ground_z', 0.0)
            parts.append(f'{m_[2] - gz:.0f} m above ground at {np.linalg.norm(m_[3:6]):.1f} m/s')
        fx = self._facts.get(tr.id)
        if fx is not None and getattr(self.feature_fn, '__name__', '') in ('features_v3', 'track_features', 'features'):
            x = fx[0]
            look = 'looks drone-like to the image model' if x[6] >= 0.6 else 'weak image evidence' if x[6] < 0.35 else 'mixed image evidence'
            parts.append(f'{look} (mean CNN score {x[6]:.2f})')
            if x[19] > 0.15 and x[20] > 0:
                parts.append(f'brightness flicker around {x[20]:.0f} Hz')
            parts.append(f'path straightness {x[16]:.2f}, turning {np.degrees(x[14]):.0f} deg per step')
        ns_ = self.nuis.state.get(tr.id)
        if ns_ is not None and ns_.powered:
            parts.append('powered flight: ' + ns_.powered_why)
        return '; '.join(parts)

    def _hist_dict(self, vh, cid):
        c = self.cfg; cam = self.trk.cams[cid]; s = c.ref_width / cam.w
        T = np.array([h[0] for h in vh])
        d = dict(xy=[np.array([h[1] * s, h[2] * s]) for h in vh], p=[h[3] for h in vh],
                 f=list(np.round((T - T[0]) * c.fps_ref).astype(int)),
                 c=[(h[4][0] if h[4] else 1.0) for h in vh],
                 a=[(np.array(h[4][1:4]) * [s * s, s, s] if h[4] else np.ones(3)) for h in vh])
        keep = np.r_[True, np.diff(d['f']) > 0]                       # drop duplicate frame indices
        d = {k: [x for x, kk in zip(v, keep) if kk] for k, v in d.items()}
        # The fused history is sampled at the fusion rate (e.g. 15 Hz), but the classifier learned from every frame at
        # fps_ref (30 Hz): features that count samples (duration, flicker spectrum, 0.4 s lags) would be off by the
        # ratio. Interpolate onto every frame index so live tracks look like the training tracks.
        f = np.asarray(d['f'], float)
        if len(f) >= 2 and f[-1] - f[0] + 1 > len(f):
            g = np.arange(int(f[0]), int(f[-1]) + 1, dtype=float)
            xy = np.asarray(d['xy'], float); A = np.asarray(d['a'], float)
            d = dict(xy=[np.array(v) for v in np.c_[np.interp(g, f, xy[:, 0]), np.interp(g, f, xy[:, 1])]],
                     p=list(np.interp(g, f, np.asarray(d['p'], float))), f=list(g.astype(int)),
                     c=list(np.interp(g, f, np.asarray(d['c'], float))),
                     a=[np.array(v) for v in np.stack([np.interp(g, f, A[:, j]) for j in range(A.shape[1])], 1)])
        return d

    def set_skyline(self, cam_id, grey_frame):
        """Commissioning: remember where the sky ends in this camera's view (see views.skyline)."""
        from .views import skyline
        self.skyline[cam_id] = skyline(grey_frame)

    def _below_skyline(self, tr, margin_px=10.0):
        """Single-camera track whose pixel lies below the commissioned skyline (terrain, vegetation, buildings).
        Unlike the horizon rule this needs no flat-ground assumption."""
        if not tr.last_hit_cam or not self.skyline: return False
        cid = max(tr.last_hit_cam, key=tr.last_hit_cam.get)
        sk = self.skyline.get(cid)
        if sk is None or cid in self.skyline_off: return False
        cam = self.trk.cams[cid]
        u, z = cam.project(tr.best().x[:3][None])           # a single-camera track lies on its viewing ray
        if z[0] <= 0: return False
        px = u[0]
        x = int(np.clip(px[0], 0, len(sk) - 1))
        return px[1] > sk[x] + margin_px

    def _below_horizon(self, tr, r_min=5.0, margin_deg=1.0, band=3.0):
        """Single-camera track (range unknown): if the viewing ray points below the horizon, every point on it
        beyond r_min is lower than camera height + r_min * tan(elevation). With the camera mounted lower than the
        3 m ground band that is a person / vehicle / animal for certain (flat-ground assumption, 1 deg margin for
        calibration). Returns an explanation or None."""
        if not tr.last_hit_cam: return None
        cid = max(tr.last_hit_cam, key=tr.last_hit_cam.get); cam = self.trk.cams[cid]
        d = tr.best().x[:3] - cam.C; n = np.linalg.norm(d)
        if n < 1e-6: return None
        el = math.degrees(math.asin(d[2] / n)) + margin_deg
        if el >= 0: return None
        hc = cam.C[2] - getattr(self.trk.cfg, 'ground_z', 0.0)
        hmax = hc + r_min * math.tan(math.radians(el))
        if hmax < band:
            return f'seen by cam{cid} {abs(el - margin_deg):.1f} deg below the horizon: at most {max(hmax, 0):.1f} m above ground'
        return None

    def update(self, t):
        c = self.cfg
        alerts = []
        for tr in self.trk.tracks:
            if not tr.confirmed:
                continue
            st = self.state.setdefault(tr.id, dict(above_since=None))
            L = self._view_logodds(tr)
            Lm = float(np.mean(L)) if L else None
            geo3d = tr.range_observable
            nl, nwhy = None, ''; bg_clutter = False; balloon_flag = False
            if geo3d:
                x = tr.best().x
                m_, P_ = tr.estimate()
                self.nuis.ground_z = getattr(self.trk.cfg, 'ground_z', 0.0)
                nl, nwhy, ns = self.nuis.update(tr.id, t, m_[:3], m_[3:6], P_[:3, :3])
                if nl == 'ground':
                    tier = 'ground_object'               # people, vehicles, animals: tracked and shown, never a drone alarm
                elif nl == 'thrown':
                    tier = 'thrown_object'               # demoted, still tracked, logged and shown
                elif nl == 'balloon':
                    # a steadily climbing drone also fits the balloon physics: keep collecting appearance evidence,
                    # and only call it a balloon while that evidence does not reach WATCH
                    tier = 'flying_object'; balloon_flag = True
                elif nl == 'landed':
                    tier = 'landed_object'               # was airborne: keeps its ID and history
                elif np.linalg.norm(x[3:]) > c.speed_max:
                    tier = 'fast_aircraft'
                else:
                    tier = 'flying_object'
                thr = c.thr_single     # strict DRONE tier: same pre-declared bar as single-camera (p >= 0.953)
            else:
                tier = 'unconfirmed_object'
                gw = self._below_horizon(tr)
                if gw is not None:
                    tier = 'ground_object'; nl, nwhy = 'ground', gw
                elif self._below_skyline(tr):
                    bg_clutter = True
                thr = c.thr_single if self.single_camera else None
            if tier in ('ground_object', 'fast_aircraft', 'thrown_object', 'landed_object'):
                st['tier'] = tier
                alerts.append(self._apply_operator(dict(id=tr.id, tier=tier, logodds=Lm, n_views=len(L),
                                   pos=tr.best().x[:3].copy() if geo3d else None,
                                   nuisance=nl, why=nwhy, prev_max=st.get('max_tier')), t))
                continue
            if self.clf is None and getattr(self, 'score_only', False) and tier in ('flying_object', 'unconfirmed_object'):
                # simulation only: there are no images, so use the tracker's accumulated detector-score evidence
                if tr.cls_llr >= 8.0 and geo3d: tier = 'DRONE'
                elif tr.cls_llr >= 3.0 and (geo3d or self.single_camera): tier = 'possible_drone'
            seeing = [cid for cid, tl in tr.last_hit_cam.items() if t - tl <= c.win_s]
            moving = bool(seeing) and all(self.cam_motion.get(cid, 0.0) > self.ego_guard for cid in seeing)
            if moving:
                st['last_win'] = t                        # camera(s) moving fast: evidence frozen, no promotion
            if self.win_clf is not None and tier is not None and t - st.get('last_win', -1e9) >= c.win_stride_s:
                st['last_win'] = t
                sz = [] if c.weight_views_by_size else None
                Lw = self._view_logodds(tr, self.win_clf, last_s=c.win_s, now=t, sizes=sz)
                if Lw:
                    # optional: a view counts by what it can resolve (0 at size_w0, 1 from size_w1); the views are still
                    # averaged, so one camera alone is unchanged, and so is a track that is tiny in every view
                    w = np.clip((np.array(sz) - c.size_w0) / (c.size_w1 - c.size_w0), 0.0, 1.0) if sz else np.zeros(0)
                    lm = float(np.dot(w, Lw) / w.sum()) if w.sum() > 0 else float(np.mean(Lw))
                    l = float(np.clip(lm, -4.0, 4.0)) * (c.win_stride_s / c.win_s)
                    st['S'] = min(max(st.get('S', 0.0) + l, -c.sprt_a), c.s_cap); st['n_win'] = st.get('n_win', 0) + 1
                    op = self.operator.get(tr.id)
                    if op is not None and op['label'] == 'not_drone':
                        op['Snew'] = min(max(op.get('Snew', 0.0) + l, -c.sprt_a), c.s_cap)
            sprt_ok = self.win_clf is None or st.get('S', 0.0) >= c.sprt_a
            veto_ok = Lm is not None and Lm >= 0.0 if self.win_clf is not None else (Lm is not None and thr is not None and Lm >= thr)
            # two levels: 'possible_drone' = sequential evidence + veto (catches far drones);
            # 'DRONE' = strict whole-track evidence (log-odds >= thr) AND sequential evidence
            if self.win_clf is not None and tier is not None and thr is not None and sprt_ok and veto_ok and not (Lm >= thr):
                if geo3d or self.single_camera:
                    tier = 'possible_drone'
            if tier is not None and tier != 'possible_drone' and thr is not None and sprt_ok and (Lm is not None and Lm >= thr if self.win_clf is not None else veto_ok):
                st['above_since'] = t if st['above_since'] is None else st['above_since']
                if self.win_clf is not None or t - st['above_since'] >= c.hold_s:
                    if geo3d or self.single_camera:
                        tier = 'DRONE' if geo3d else 'DRONE_single'
            elif Lm is not None and thr is not None and Lm < thr - 1.0:
                st['above_since'] = None
            if tier in ('flying_object', 'unconfirmed_object') and self.win_clf is not None and st.get('S', 0.0) >= c.watch_a \
                    and Lm is not None and Lm >= 0.0 and (geo3d or self.single_camera):
                tier = 'WATCH'
            # hysteresis: once a track reached possible_drone / DRONE it keeps that level while the evidence stays
            # above WATCH, so the operator does not see the level flicker with every half-second window
            hi = st.get('max_tier')
            if hi in ('possible_drone', 'DRONE', 'DRONE_single') and tier in ('flying_object', 'unconfirmed_object', 'WATCH', 'possible_drone') \
                    and st.get('S', 0.0) >= c.watch_a and not balloon_flag and not bg_clutter:
                lift = {'possible_drone': 2, 'DRONE_single': 2.5, 'DRONE': 3}
                if lift[hi] > {'possible_drone': 2}.get(tier, 0):
                    tier = hi if (geo3d or hi != 'DRONE') else tier
            if balloon_flag and tier == 'flying_object':
                tier = 'balloon_object'              # balloon physics and no drone evidence (yet)
            if bg_clutter and tier in ('unconfirmed_object', 'flying_object'):
                # one camera, below the skyline: grass / branches / terrain can't be told from a low drone by
                # geometry, so the track stays quiet until drone evidence reaches WATCH or higher
                tier = 'background_clutter'; nl, nwhy = 'background', 'one camera, below the skyline (terrain / vegetation)'
            if tier:
                st['tier'] = tier
                rank = {'unconfirmed_object': 0, 'flying_object': 1, 'WATCH': 1.5, 'possible_drone': 2, 'DRONE_single': 2.5, 'DRONE': 3}
                if rank.get(tier, 0) >= rank.get(st.get('max_tier'), -1): st['max_tier'] = tier
                if nl is not None and nwhy and tier in ('background_clutter', 'balloon_object', 'ground_object'):
                    why = nwhy
                else:
                    why = self._explain(tr, tier, st, Lm, len(L), geo3d)
                    if tier == 'balloon_object' and nwhy:
                        why = nwhy + '; ' + why
                alerts.append(self._apply_operator(dict(id=tr.id, tier=tier, logodds=Lm, n_views=len(L),
                                   pos=tr.best().x[:3].copy() if geo3d else None, nuisance=nl, why=why,
                                   sprt=st.get('S')), t))
        return alerts
