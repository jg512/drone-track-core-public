"""Asynchronous N-view 3D multi-target tracker driven by 2D pixel detections.

Design (see README):
* Every camera frame is processed on its own, at its own (offset-corrected) timestamp.
  1 camera, 2 cameras or 20 cameras use exactly the same code path.
* A 3D track is a *group* of Gaussian hypotheses (a Gaussian sum). Tracks born from
  two or more views have one hypothesis; tracks born from a single view get a bank of
  hypotheses spread in inverse depth along the viewing ray. The bank collapses when a
  second view sees the target, through negative information (a hypothesis that should
  have been seen by a camera but was not loses weight), or through motion over time.
* Association happens per camera: all 3D tracks are projected into the camera that just
  produced a frame, and matched to its detections (Hungarian on mixture log-likelihood
  ratio versus clutter). Cost is linear in the number of cameras.
* Detections that are not explained by a 3D track feed small per-camera 2D tracklets.
  Tracklets from different cameras whose rays agree over time start a 3D track
  (multi-view birth); a tracklet nobody else confirms starts a depth-hypothesis bank
  (single-view birth).
* Existence is scored with a log-likelihood ratio; drone-vs-bird class with a separate
  accumulated log-odds from detector scores and kinematics.
"""
from __future__ import annotations
import logging
import math
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import Camera, closest_point_rays

log = logging.getLogger(__name__)

LOG2PI = math.log(2 * math.pi)


@dataclass
class TrackerConfig:
    sigma_px: float = 1.5           # detection noise (px)
    sigma_rot: float = 0.0005       # extrinsic rotation uncertainty (rad) -> added pixel noise
    sigma_t: float = 0.003          # timestamp uncertainty (s) -> added pixel noise
    q_acc: float = 4.0              # white-noise acceleration PSD (m^2/s^3)
    p_detect: float = 0.85
    clutter_per_frame: float = 2.0  # expected false detections per frame per camera
    gate_chi2: float = 16.0         # gating threshold on 2D Mahalanobis (2 dof)
    # births
    n_birth_multi: int = 3          # tracklet hits before trying a multi-view birth
    n_birth_single: int = 8         # tracklet hits before falling back to single-view birth
    confirm_llr_birth_gate: bool = True  # fast birth only with CNN evidence >= confirm_llr (False: plain 3-hit birth)
    single_cam_fast_birth: bool = False  # one camera: early birth for tracklets with CNN evidence >= confirm_llr (tested: more false tracks, MOTA worse; off)
    reproj_tol_px: float = 6.0      # multi-view birth consistency
    min_depth: float = 3.0
    max_depth: float = 400.0
    n_depth_hyp: int = 8
    v_max: float = 25.0             # max plausible target speed (m/s)
    tracklet_timeout: float = 0.4
    tracklet_gate_px: float = 60.0
    # track management
    confirm_llr: float = 8.0
    cnn_confirm: bool = False       # single camera: CNN evidence (cls_llr) also counts towards confirm_llr (untested, off)
    delete_time_tentative: float = 0.5
    delete_time_confirmed: float = 1.5
    max_pos_std: float = 60.0       # delete multi-view tracks that diverge
    hyp_prune: float = 1e-3
    merge_chi2: float = 11.3
    single_view_birth: bool = True
    codetect_guard: bool = False    # never merge two tracks that were assigned different detections in one frame
    codetect_window: float = 1.0    # s
    bank_2d_gate: bool = False      # single-view (banked) confirmed tracks: image-plane continuity gate per camera
    bank_2d_max_gap: float = 2.0    # s: a camera that has not seen the banked track this long cannot update it
    stale_reassoc_s: float = 0.0    # >0: confirmed tracks unseen this long by all cameras cannot take single detections
    reid_2d: bool = False           # image-plane (time-based) re-ID for single-camera tracks
    reid_2d_stale: float = 0.3      # s without hits before a live single-camera track is a re-ID candidate
    reid_strict: bool = False       # positive data evidence required; long-gap 3D re-acquisition needs >=2 views
    reid_min_evidence: float = 2.3  # nats of evidence beyond the prior
    reid_gap_3d: float = 2.0        # s
    reid_lr: bool = False           # likelihood-ratio re-ID of births vs coasting/dormant tracks (delayed commitment)
    reid_prior: float = 2.3         # nats: a confirmed track lost < dormant_time is ~10x likelier to reappear than a new object
    reid_commit: float = 4.6        # nats: LLR(continuation vs new object) needed to commit
    reid_llr_margin: float = 4.6    # delayed-commit re-ID: log-likelihood-ratio lead (nats) over the second-best
                                    # candidate. (Until 1.5 this shared one field with the Mahalanobis gap below,
                                    # so the effective value was 4.6, not the 2.3 the old comment said; kept at 4.6.)
    reid_max_obs: int = 20          # pending decisions resolve to 'new object' after this many observations
    stale_max_std: float = 3.0         # m: coasted-state spread allowed for re-ID among other objects
    stale_max_std_crowded: float = 6.0 # m: allowed only when no other confirmed object is nearby
    ground_gate: bool = False       # physics: nothing we track flies below the ground. 3D tracks / depth hypotheses
                                    # confidently underground (z + 3 sigma < ground_z - ground_margin) are ghosts from
                                    # cross-camera clutter coincidences and are removed
    ground_margin: float = 1.5
    heir_on_delete: bool = False    # a deleted track's ID passes to the unique younger track continuing its last pixels
    tracklet_identity: bool = False # births inherit the ID of the confirmed track their tracklets were feeding
    robust_nu: float = 0.0          # >0: Student-t measurement model (dof nu): heavy-tailed gating + EM down-weighting
    robust_gate: float = 100.0      # Mahalanobis^2 gate used with the robust model
    miss_markov: float = 0.0        # >0: P(miss | target present, missed last frame in this camera) (correlated misses)
    clutter_map: bool = False       # learn a per-camera spatial clutter density (persistent distractors)
    cmap_cell: int = 16             # px
    cmap_decay: float = 0.995       # per frame (~200 frames memory)
    ground_z: float = 0.0           # world z of the ground (site survey); altitude outputs are relative to it
    fusion_hz: float = 0.0          # >0: fuse at most this many frames per second per camera (Pi budget; detector may run faster)
    birth_backoff_max: float = 0.2  # s: >0.2 enables exponential retry back-off for failing birth tracklets
    birth_hz: float = 0.0           # >0: run tracklet->track birth logic at most this often per camera (Pi budget)
    births_from_all: bool = True    # tracklets see ALL detections; births skip only if 3D-explained (anti-hijack)
    explained_radius: float = 3.0   # m: a multi-view birth this close to an existing track is the same target
    merge_radius: float = 1.5       # m: tracks closer than this with similar velocity are duplicates
    obs_window: float = 0.5         # a track is 3D-observable only if >=2 cameras hit it within this window
    obs_max_std: float = 0.0        # ... or (if >0) while its largest position std is below this (m)
    obs_cov_mode: bool = False      # v2: 3D/bearing switch purely on covariance (obs_max_std) instead of hit windows
    dormant_tau: float = 3.0        # s, Ornstein-Uhlenbeck velocity correlation time for coasting dormant tracks
    reid_chi2_margin: float = 4.6   # dormant-track re-ID: Mahalanobis^2 gap best vs second-best (likelihood ratio ~10)
    dormant_max_std: float = 40.0   # re-ID only while the lost track's predicted position std is below this (m)
    dormant_time: float = 0.0       # v2: keep deleted confirmed tracks this long for ID re-identification
    rebank_after: float = 0.5       # single-camera support longer than this ...
    rebank_std: float = 3.0         # ... with along-ray std above this (m) -> turn back into a depth bank
    negative_info: bool = True
    # online self-calibration (time offset + small pointing correction per camera), learned from
    # confirmed tracks that are seen by >= calib_min_cams cameras
    online_calib: bool = False
    calib_gain_t: float = 0.02
    calib_gain_r: float = 0.01
    calib_min_cams: int = 2          # clock offsets: relative offsets are observable from 2 cameras
    calib_min_cams_rot: int = 3      # pointing correction needs >= 3 cameras to be identifiable
    calib_max_dt: float = 0.3
    calib_clock: bool = True         # estimate per-camera clock offsets online
    calib_rot: bool = True           # estimate per-camera pointing corrections online
    calib_kf: bool = True            # Kalman-filtered calibration (confidence-weighted, anchored) instead of fixed gains
    calib_sigma_t0: float = 0.05     # prior std of each camera's clock error (s)
    calib_q_t: float = 1e-6          # clock drift process noise (s^2/s)
    calib_sigma_r0: float = 0.0035   # prior std of each camera's pointing error (rad, ~0.2 deg)
    calib_q_r: float = 1e-9          # pointing drift process noise (rad^2/s)
    calib_model_px: float = 2.0      # unmodelled residual (px) added to the calibration measurement noise
    # adaptive per-camera measurement noise from normalised innovation statistics (NIS);
    # a badly synchronised / calibrated camera gets down-weighted instead of being gated out
    adaptive_noise: bool = False
    nis_outer_gate: float = 150.0
    noise_scale_max: float = 25.0
    nis_min_score: float = 0.5        # only likely-target detections feed the noise estimate


@dataclass
class Hyp:
    x: np.ndarray   # [px,py,pz,vx,vy,vz]
    P: np.ndarray
    logw: float = 0.0


_next_id = [1]


def _new_id():
    i = _next_id[0]
    _next_id[0] += 1
    return i


@dataclass
class Track3D:
    hyps: list
    t: float
    id: int = field(default_factory=_new_id)
    llr: float = 0.0
    hits: int = 0
    confirmed: bool = False
    last_hit: float = 0.0
    born: float = 0.0
    cls_llr: float = 0.0
    cams_seen: set = field(default_factory=set)
    multi_view: bool = False   # True once >=2 cameras have contributed
    last_hit_cam: dict = field(default_factory=dict)
    obs_window: float = 1.0
    obs_max_std: float = 0.0
    obs_cov_mode: bool = False
    collapsed_at: float = -1e9
    cams_since_bank: set = field(default_factory=set)   # cameras that hit since the last re-bank
    banked: bool = False                                 # True once re-banked (needs 2-camera re-confirmation)
    miss_run: dict = field(default_factory=dict)        # camera -> consecutive misses while in view
    last3d: object = None                                # (t, Hyp copy) last trusted 3D state before re-banking   # time a hypothesis bank last collapsed to one hypothesis

    def weights(self):
        lw = np.array([h.logw for h in self.hyps])
        w = np.exp(lw - lw.max())
        return w / w.sum()

    def estimate(self):
        """Mixture mean and covariance."""
        w = self.weights()
        X = np.array([h.x for h in self.hyps])
        m = w @ X
        P = sum(wi * (h.P + np.outer(h.x - m, h.x - m)) for wi, h in zip(w, self.hyps))
        return m, P

    def best(self):
        return self.hyps[int(np.argmax([h.logw for h in self.hyps]))]

    @property
    def range_observable(self):
        key = (self.t, len(self.hyps), id(self.hyps[0]) if self.hyps else 0, self.banked, len(self.cams_since_bank))
        if getattr(self, '_obs_key', None) == key and getattr(self, '_obs_P', None) is (self.hyps[0].P if self.hyps else None):
            return self._obs_val
        v = self._range_observable()
        self._obs_key = key; self._obs_P = self.hyps[0].P if self.hyps else None; self._obs_val = v
        return v

    def _range_observable(self):
        # 3D position is only trusted once >= 2 cameras have contributed (a single-view bank pruned
        # to one hypothesis by clutter / negative information is still range-ambiguous)
        if len(self.hyps) != 1 or not self.multi_view:
            return False
        if self.obs_cov_mode:
            if self.banked and len(self.cams_since_bank) < 2:
                return False
            return float(np.sqrt(np.linalg.eigvalsh(self.hyps[0].P[:3, :3])[-1])) < self.obs_max_std
        if sum(1 for tl in self.last_hit_cam.values() if self.t - tl <= self.obs_window) >= 2:
            return True
        if self.obs_max_std > 0:
            return float(np.sqrt(np.linalg.eigvalsh(self.hyps[0].P[:3, :3])[-1])) < self.obs_max_std
        return False


@dataclass
class Tracklet2D:
    cam: object
    x: np.ndarray     # [u,v,du,dv]
    P: np.ndarray
    t: float
    hist: list        # [(t, u, v, score)]
    id: int = field(default_factory=_new_id)
    hits: int = 1
    owner: object = None    # id of the confirmed 3D track this 2D tracklet has been feeding (identity carrier)


def _cv_FQ(dt, q, dim=3):
    F = np.eye(2 * dim)
    F[:dim, dim:] = dt * np.eye(dim)
    Q = np.zeros((2 * dim, 2 * dim))
    Q[:dim, :dim] = q * dt**3 / 3 * np.eye(dim)
    Q[:dim, dim:] = Q[dim:, :dim] = q * dt**2 / 2 * np.eye(dim)
    Q[dim:, dim:] = q * dt * np.eye(dim)
    return F, Q


class MultiViewTracker:
    def __init__(self, cameras, config: TrackerConfig | None = None):
        self.cams = {c.id: c for c in cameras}
        self.cfg = config or TrackerConfig()
        _next_id[0] = 1                       # deterministic: IDs restart per tracker instance
        self.tracks: list[Track3D] = []
        self.tracklets: dict = {c.id: [] for c in cameras}
        self.t = None
        self.noise_scale = {c.id: 1.0 for c in cameras}
        self.dormant = []   # (time_deleted, Track3D)
        self.dormant2d = [] # single-camera tracks (image-plane re-ID)
        self.nis_ema = {c.id: 2.0 for c in cameras}

    def add_camera(self, cam: Camera):
        self.cams[cam.id] = cam
        self.tracklets.setdefault(cam.id, [])
        self.noise_scale.setdefault(cam.id, 1.0); self.nis_ema.setdefault(cam.id, 2.0)

    def remove_camera(self, cam_id):
        """Hot-remove a camera (failure, maintenance). Tracks keep running on the remaining views."""
        self.cams.pop(cam_id, None); self.tracklets.pop(cam_id, None)
        for tr in self.tracks + [d for _, d in self.dormant] + [d for _, d in self.dormant2d]:
            for attr in ('last_hit_cam', 'miss_run', 'view_hist', 'last_px'):
                dct = getattr(tr, attr, None)
                if isinstance(dct, dict): dct.pop(cam_id, None)
            if hasattr(tr, 'cams_since_bank'): tr.cams_since_bank.discard(cam_id)
        for dct in (self.__dict__.get('_last_fuse', {}), self.__dict__.get('_last_birth', {})):
            dct.pop(cam_id, None)

    # ------------------------------------------------------------------------------
    def _predict(self, t):
        """Batched constant-velocity prediction of every hypothesis of every track."""
        hs, dts = [], []
        for tr in self.tracks:
            dt = t - tr.t
            if dt <= 0:
                continue
            for h in tr.hyps:
                hs.append(h); dts.append(dt)
            tr.t = t
        if not hs:
            return
        q = self.cfg.q_acc
        dt = np.array(dts)[:, None, None]
        X = np.array([h.x for h in hs]); P = np.array([h.P for h in hs])
        X[:, :3] += dt[:, :, 0] * X[:, 3:]
        Ppp, Ppv, Pvv = P[:, :3, :3], P[:, :3, 3:], P[:, 3:, 3:]
        Pvp = P[:, 3:, :3]
        I = np.eye(3)
        nPpp = Ppp + dt * (Pvp + Ppv) + dt**2 * Pvv + q * dt**3 / 3 * I
        nPpv = Ppv + dt * Pvv + q * dt**2 / 2 * I
        nPvv = Pvv + q * dt * I
        P = np.concatenate([np.concatenate([nPpp, nPpv], 2), np.concatenate([np.transpose(nPpv, (0, 2, 1)), nPvv], 2)], 1)
        for i, h in enumerate(hs):
            h.x = X[i]; h.P = P[i]

    def _meas_noise(self, cam, J, v):
        c = self.cfg
        f = cam.K[0, 0]
        pxvel = np.linalg.norm(J @ v)
        s2 = c.sigma_px**2 + (f * c.sigma_rot) ** 2 + (pxvel * c.sigma_t) ** 2
        return s2 * self.noise_scale.get(cam.id, 1.0) * np.eye(2)

    def update(self, cam_id, t_cam, dets, scores=None, attrs=None):
        """Process one frame. dets: (M,2) undistorted pixel coords. scores: (M,) in [0,1]
        (drone probability from the detector; None -> 0.5). attrs: optional (M,4) per-detection
        [contrast, area_px, width_px, height_px] kept per view for the track classifier / alarm stack."""
        cam = self.cams[cam_id]
        c = self.cfg
        t = t_cam + cam.time_offset
        if c.fusion_hz > 0:
            lf = self.__dict__.setdefault('_last_fuse', {})
            if t - lf.get(cam_id, -1e9) < 1.0 / c.fusion_hz - 1e-6:
                return
            lf[cam_id] = t
        dets = np.asarray(dets, float).reshape(-1, 2)
        M = len(dets)
        scores = np.full(M, 0.5) if scores is None else np.asarray(scores, float)
        self._predict(t)
        self.t = t
        log_clutter = math.log(max(c.clutter_per_frame, 1e-9) / (cam.w * cam.h))
        log_clutter_j = None
        if c.clutter_map:
            cm = self.__dict__.setdefault('_cmap', {})
            gw, gh = cam.w // c.cmap_cell + 1, cam.h // c.cmap_cell + 1
            G = cm.get(cam_id)
            if G is None:
                G = cm[cam_id] = np.zeros((gh, gw))
            G *= c.cmap_decay
            if M:
                ci = np.clip((dets[:, 0] // c.cmap_cell).astype(int), 0, gw - 1)
                ri = np.clip((dets[:, 1] // c.cmap_cell).astype(int), 0, gh - 1)
                # local density (detections / frame / px), 3x3 smoothed, before adding this frame
                Gp = np.pad(G, 1)
                loc = sum(Gp[ri + 1 + dy, ci + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9.0
                dens = loc * (1 - c.cmap_decay) / (c.cmap_cell ** 2)
                log_clutter_j = np.log(np.maximum(dens, math.exp(log_clutter)))
                np.add.at(G, (ri, ci), 1.0)
        logpd = math.log(c.p_detect)

        # --- per-hypothesis predicted measurements ---------------------------------
        G = len(self.tracks)
        cost = np.full((G, M), np.inf)
        inview_frac = np.zeros(G)
        # batched projection / innovation covariance for all hypotheses of all tracks
        allh, owner, wts = [], [], []
        for gi, tr in enumerate(self.tracks):
            w = tr.weights()
            for h, wi in zip(tr.hyps, w):
                allh.append(h); owner.append(gi); wts.append(wi)
        cache = [[] for _ in range(G)]
        if allh:
            X = np.array([h.x for h in allh]); P33 = np.array([h.P[:3, :3] for h in allh])
            R = cam.R; Kc = cam.K
            Xc = (X[:, :3] - cam.C) @ R.T
            z = Xc[:, 2]
            zs = np.where(np.abs(z) < 1e-6, 1e-6, z)
            u, v = Xc[:, 0] / zs, Xc[:, 1] / zs
            fx, fy, sk, cx, cy = Kc[0, 0], Kc[1, 1], Kc[0, 1], Kc[0, 2], Kc[1, 2]
            PX = np.stack([fx * u + sk * v + cx, fy * v + cy], axis=1)
            dn = np.zeros((len(allh), 2, 3))
            dn[:, 0, 0] = 1 / zs; dn[:, 0, 2] = -Xc[:, 0] / zs**2
            dn[:, 1, 1] = 1 / zs; dn[:, 1, 2] = -Xc[:, 1] / zs**2
            Kp = np.array([[fx, sk], [0, fy]])
            J = np.einsum('ij,njk,kl->nil', Kp, dn, R)                      # (n,2,3)
            pxvel = np.linalg.norm(np.einsum('nij,nj->ni', J, X[:, 3:]), axis=1)
            s2 = (c.sigma_px**2 + (fx * c.sigma_rot) ** 2 + (pxvel * c.sigma_t) ** 2) * self.noise_scale.get(cam.id, 1.0)
            S = np.einsum('nij,njk,nlk->nil', J, P33, J)
            S[:, 0, 0] += s2; S[:, 1, 1] += s2
            det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
            det = np.maximum(det, 1e-12)
            Si = np.empty_like(S)
            Si[:, 0, 0] = S[:, 1, 1] / det; Si[:, 1, 1] = S[:, 0, 0] / det
            Si[:, 0, 1] = -S[:, 0, 1] / det; Si[:, 1, 0] = -S[:, 1, 0] / det
            logdet = np.log(det)
            front = z > 0.5
            inside = front & (PX[:, 0] >= 0) & (PX[:, 0] < cam.w) & (PX[:, 1] >= 0) & (PX[:, 1] < cam.h)
            if M:
                r = dets[None, :, :] - PX[:, None, :]                             # (n,M,2)
                d2 = np.einsum('nmi,nij,nmj->nm', r, Si, r)
                if c.robust_nu > 0:
                    nu = c.robust_nu
                    ll = np.where((d2 < c.robust_gate) & front[:, None],
                                  -0.5 * (nu + 2) * np.log1p(d2 / nu) - 0.5 * logdet[:, None] - LOG2PI
                                  + np.log(np.maximum(np.array(wts), 1e-300))[:, None], -np.inf)
                else:
                    ll = np.where((d2 < c.gate_chi2) & front[:, None],
                                  -0.5 * (d2 + logdet[:, None]) - LOG2PI + np.log(np.maximum(np.array(wts), 1e-300))[:, None],
                                  -np.inf)
            owner = np.array(owner)
            for k, h in enumerate(allh):
                gi = owner[k]
                if not front[k]:
                    cache[gi].append(None)
                    continue
                H = np.zeros((2, 6)); H[:, :3] = J[k]
                cache[gi].append((PX[k], H, S[k], Si[k], float(logdet[k]), bool(inside[k])))
                if inside[k]:
                    inview_frac[gi] += wts[k]
            if M:
                for gi in range(G):
                    rows = ll[owner == gi]
                    if not len(rows):
                        continue
                    mx = rows.max(axis=0)
                    valid = np.isfinite(mx)
                    if not valid.any():
                        continue
                    lse = mx[valid] + np.log(np.exp(rows[:, valid] - mx[valid]).sum(axis=0))
                    lc = log_clutter if log_clutter_j is None else log_clutter_j[valid]
                    cost[gi, valid] = -(logpd + lse - lc)

        if c.bank_2d_gate and G and M:
            # A confirmed track without a trusted 3D fix (single-view bank) may only take detections that continue its
            # OWN image-plane motion in this camera. A bank spans a long line of depth hypotheses, so a plain 3D gate
            # accepts any target along the ray; that is how a lost track slides onto another drone (hijack).
            for gi, tr in enumerate(self.tracks):
                if not tr.confirmed or tr.range_observable or not np.isfinite(cost[gi]).any():
                    continue
                vh = tr.__dict__.get('view_hist', {}).get(cam_id)
                if not vh or t - vh[-1][0] > c.bank_2d_max_gap:
                    cost[gi, :] = np.inf                       # this camera lost it: re-acquire only via birth + re-ID
                    continue
                h = vh[-10:]
                T_ = np.array([q[0] for q in h]); U = np.array([[q[1], q[2]] for q in h]); tl = T_[-1]
                if len(h) >= 3:
                    A = np.c_[np.ones(len(T_)), T_ - tl]; coef, *_ = np.linalg.lstsq(A, U, rcond=None)
                    pred = coef[0] + coef[1] * (t - tl); s2 = max(float(np.mean((U - A @ coef) ** 2)), 1.0)
                else:
                    pred = U[-1]; s2 = 4.0
                dt_ = t - tl
                var = s2 + c.sigma_px ** 2 + 4e4 * dt_ ** 3 / 3 + (100.0 * dt_) ** 2 * (len(h) < 3)
                d2 = np.sum((dets - pred) ** 2, axis=1) / var
                cost[gi, d2 > 13.8] = np.inf
        if c.stale_reassoc_s > 0 and G and M:
            # a track that has received no measurement from ANY camera for a while may not grab single detections
            # (coast-and-capture hijack); it can only come back through a birth + likelihood-ratio re-ID
            for gi, tr in enumerate(self.tracks):
                if tr.confirmed and t - tr.last_hit > c.stale_reassoc_s:
                    cost[gi, :] = np.inf
        assigned_det = set()
        assigned_trk = {}
        if G and M:
            big = 1e6
            C = np.where(np.isfinite(cost), cost, big)
            ri, ci = linear_sum_assignment(C)
            for r_, c_ in zip(ri, ci):
                if C[r_, c_] < 0:
                    assigned_trk[r_] = c_
                    assigned_det.add(c_)

        if c.codetect_guard and len(assigned_trk) > 1:
            # two tracks that took DIFFERENT detections in the same frame are two real objects: remember it,
            # so that the duplicate-merge step can never fuse them (merging two close drones into one track)
            cd = self.__dict__.setdefault('_codet', {})
            ids_ = sorted(self.tracks[g].id for g in assigned_trk)
            for a_ in range(len(ids_)):
                for b_ in range(a_ + 1, len(ids_)):
                    cd[(ids_[a_], ids_[b_])] = t
        if c.adaptive_noise:
            self._adapt_noise(cam_id, cache, dets, assigned_trk, assigned_det, scores)

        # --- update tracks ------------------------------------------------------------
        for gi, tr in enumerate(self.tracks):
            entries = cache[gi]
            if gi in assigned_trk:
                j = assigned_trk[gi]
                z = dets[j]
                if c.online_calib and tr.confirmed and tr.range_observable and len(tr.cams_seen) >= c.calib_min_cams:
                    self._calib_step(cam, tr, entries[0], z)
                new_hyps = []
                for h, e in zip(tr.hyps, entries):
                    if e is None:
                        continue
                    px, H, S, Si, logdet, _ = e
                    r = z - px
                    d2 = r @ Si @ r
                    if c.robust_nu > 0:
                        if d2 > c.robust_gate * 1.5:
                            continue
                        wgt = (c.robust_nu + 2) / (c.robust_nu + d2)      # Student-t EM weight
                        Rm0 = S - H @ h.P @ H.T
                        S = H @ h.P @ H.T + Rm0 / wgt
                        Si = np.linalg.inv(S)
                        logdet = math.log(max(np.linalg.det(S), 1e-12))
                        d2 = r @ Si @ r
                    elif d2 > c.gate_chi2 * 2.5:
                        continue
                    K = h.P @ H.T @ Si
                    h.x = h.x + K @ r
                    IKH = np.eye(6) - K @ H
                    Rm = S - H @ h.P @ H.T
                    h.P = IKH @ h.P @ IKH.T + K @ Rm @ K.T   # Joseph form
                    h.P = 0.5 * (h.P + h.P.T)
                    h.logw += -0.5 * (d2 + logdet)
                    new_hyps.append(h)
                if not new_hyps:
                    continue
                tr.hyps = new_hyps
                tr.llr = min(tr.llr + max(-cost[gi, j], 0.0), 40.0)
                tr.hits += 1
                tr.last_hit = t
                tr.last_hit_cam[cam_id] = t
                tr.__dict__.setdefault('last_px', {})[cam_id] = (t, np.array(z, float))
                if getattr(tr, 'reid', None):
                    self._reid_update(tr, cam_id, t, np.asarray(z, float))
                vh = tr.__dict__.setdefault('view_hist', {}).setdefault(cam_id, [])
                vh.append((t, float(z[0]), float(z[1]), float(scores[j]), None if attrs is None else tuple(attrs[j])))
                if len(vh) > 600: del vh[:len(vh) - 600]
                tr.miss_run[cam_id] = 0
                if tr.banked:
                    tr.cams_since_bank.add(cam_id)
                if cam_id not in tr.cams_seen:
                    tr.cams_seen.add(cam_id)
                if len(tr.cams_seen) >= 2:
                    tr.multi_view = True
                s = float(np.clip(scores[j], 1e-3, 1 - 1e-3))
                tr.cls_llr = float(np.clip(tr.cls_llr + np.clip(math.log(s / (1 - s)), -2, 2), -30, 30))
            else:
                # negative information: hypotheses that should have been seen lose weight
                run = tr.miss_run.get(cam_id, 0)
                if c.miss_markov > 0 and run > 0:
                    lmiss = math.log(c.miss_markov)              # a continued miss is weak evidence
                    pd_eff = 1 - c.miss_markov
                else:
                    lmiss = math.log(1 - c.p_detect)
                    pd_eff = c.p_detect
                if inview_frac[gi] > 0:
                    tr.miss_run[cam_id] = run + 1
                if c.negative_info:
                    for h, e in zip(tr.hyps, entries):
                        if e is not None and e[5]:
                            h.logw += lmiss
                if inview_frac[gi] > 0:
                    tr.llr += math.log(1 - pd_eff * inview_frac[gi])
            self._normalise_prune(tr)

        # --- unexplained detections -> 2D tracklets -> births ------------------------------
        free = list(range(M)) if c.births_from_all else [j for j in range(M) if j not in assigned_det]
        d2tl = self._update_tracklets(cam, t, dets[free] if free else np.zeros((0, 2)),
                                      scores[free] if free else np.zeros(0))
        if c.tracklet_identity and c.births_from_all:
            for gi, j in assigned_trk.items():
                tr = self.tracks[gi]
                if tr.confirmed and j in d2tl:
                    d2tl[j].owner = tr.id
        lb = self.__dict__.setdefault('_last_birth', {})
        if c.birth_hz <= 0 or t - lb.get(cam_id, -1e9) >= 1.0 / c.birth_hz:
            lb[cam_id] = t
            self._births(cam, t)
            self._manage(t, full=True)
        else:
            self._manage(t, full=False)

    # ------------------------------------------------------------------------------
    def _adapt_noise(self, cam_id, cache, dets, assigned_trk, assigned_det, scores):
        c = self.cfg
        samples = []
        for gi, tr in enumerate(self.tracks):
            if not (tr.confirmed and tr.range_observable):
                continue
            e = cache[gi][0]
            if e is None or not e[5]:
                continue
            px, H, S, Si, logdet, _ = e
            if gi in assigned_trk:
                if scores[assigned_trk[gi]] < c.nis_min_score:
                    continue
                r = dets[assigned_trk[gi]] - px
                samples.append(float(r @ Si @ r))
            elif len(dets):
                free = [j for j in range(len(dets)) if j not in assigned_det and scores[j] >= c.nis_min_score]
                if free:
                    r = dets[free] - px
                    d2 = np.einsum('ij,jk,ik->i', r, Si, r)
                    k = int(np.argmin(d2))
                    if d2[k] < c.nis_outer_gate:
                        samples.append(float(d2[k]))
        for x in samples:
            self.nis_ema[cam_id] = 0.98 * self.nis_ema[cam_id] + 0.02 * min(x, c.nis_outer_gate)
            sc = self.noise_scale[cam_id]
            if self.nis_ema[cam_id] > 4.0:
                sc *= 1.02
            elif self.nis_ema[cam_id] < 1.5:
                sc *= 0.98
            self.noise_scale[cam_id] = float(np.clip(sc, 1.0, c.noise_scale_max))

    def _calib_step(self, cam, tr, entry, z):
        """Online calibration. KF mode: per-camera scalar Kalman filter for the clock offset (measurement =
        along-track residual / image speed) and a 2-D small-angle filter for pointing, with uncertainty-
        derived gains; clock offsets are anchored to zero mean across cameras (common shift unobservable)."""
        if entry is None:
            return
        c = self.cfg
        px, H, S, Si, logdet, _ = entry
        r = z - px
        if r @ Si @ r > c.gate_chi2:
            return
        h = tr.hyps[0]
        udot = H[:, :3] @ h.x[3:]
        sp2 = float(udot @ udot)
        if not c.calib_kf:
            if sp2 > 40.0 ** 2:
                dt = float(np.clip(float(r @ udot) / sp2, -0.05, 0.05))
                cam.time_offset += c.calib_gain_t * dt
                cam.time_offset = float(np.clip(cam.time_offset, cam.__dict__.setdefault('_t0', cam.time_offset) - c.calib_max_dt,
                                                cam._t0 + c.calib_max_dt))
                r = r - udot * dt
            if len(tr.cams_seen) < c.calib_min_cams_rot:
                return
            f = cam.K[0, 0]
            dth = np.array([-r[1] / f, r[0] / f, 0.0]) * c.calib_gain_r
            self._apply_rot(cam, dth)
            return
        st = self.__dict__.setdefault('_calib', {})
        cs = st.setdefault(cam.id, dict(Pt=c.calib_sigma_t0 ** 2, Pr=np.eye(2) * c.calib_sigma_r0 ** 2, last=self.t, dt_acc=0.0,
                                        t0=cam.time_offset))
        el = max(self.t - cs['last'], 0.0); cs['last'] = self.t
        cs['Pt'] += c.calib_q_t * el; cs['Pr'] = cs['Pr'] + np.eye(2) * c.calib_q_r * el
        # measurement noise in pixels: filter innovation covariance (target uncertainty + noise) + model error
        Rpx = S + np.eye(2) * c.calib_model_px ** 2
        if c.calib_clock and sp2 > 20.0 ** 2:
            # clock: r ~ udot * dt  -> scalar measurement along the image velocity direction
            ud = udot / math.sqrt(sp2)
            y = float(r @ ud)                       # px along track
            Hm = math.sqrt(sp2)                     # px per second of clock error
            Rm = float(ud @ Rpx @ ud)
            K = cs['Pt'] * Hm / (Hm * cs['Pt'] * Hm + Rm)
            ddt = K * y
            cs['Pt'] *= (1 - K * Hm)
            cam.time_offset += ddt
            r = r - udot * ddt
            # anchor: keep the mean correction across cameras at zero (common clock shift is unobservable)
            others = [(cid, x) for cid, x in st.items() if cid != cam.id]
            if others:
                mean_corr = (sum(self.cams[cid].time_offset - x['t0'] for cid, x in st.items())) / len(st)
                for cid, x in st.items():
                    self.cams[cid].time_offset -= mean_corr
        if not c.calib_rot or len(tr.cams_seen) < c.calib_min_cams_rot:
            return
        if self.t - cs.get('last_rot', -1e9) < 0.1:          # pointing drifts slowly: <=10 Hz per camera
            return
        cs['last_rot'] = self.t
        # pointing: r ~ f * [dth_y, -dth_x]  (small angles)
        f = cam.K[0, 0]
        Hr = np.array([[0.0, f], [-f, 0.0]])        # maps (dth_x, dth_y) -> pixel shift
        Sr = Hr @ cs['Pr'] @ Hr.T + Rpx
        Kr = cs['Pr'] @ Hr.T @ np.linalg.inv(Sr)
        dth2 = Kr @ r
        cs['Pr'] = (np.eye(2) - Kr @ Hr) @ cs['Pr']
        self._apply_rot(cam, np.array([dth2[0], dth2[1], 0.0]))

    @staticmethod
    def _apply_rot(cam, dth):
        th = np.linalg.norm(dth)
        if th > 0:
            k = dth / th
            Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            Rc = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
            cam.R = Rc @ cam.R
        cam.__dict__['_n_rot'] = cam.__dict__.get('_n_rot', 0) + 1
        if cam._n_rot % 50 == 0:
            u, _, vt = np.linalg.svd(cam.R)
            cam.R = u @ vt

    def _normalise_prune(self, tr):
        if len(tr.hyps) == 1:
            tr.hyps[0].logw = 0.0
            return
        n_before = len(tr.hyps)
        self._normalise_prune_inner(tr)
        if n_before > 1 and len(tr.hyps) == 1:
            tr.collapsed_at = tr.t

    def _normalise_prune_inner(self, tr):
        lw = np.array([h.logw for h in tr.hyps])
        lw -= lw.max()
        for h, l in zip(tr.hyps, lw):
            h.logw = float(l)
        keep = [h for h in tr.hyps if math.exp(h.logw) > self.cfg.hyp_prune]
        tr.hyps = keep if keep else [tr.best()]
        # merge near-identical hypotheses
        if len(tr.hyps) > 1:
            hs = sorted(tr.hyps, key=lambda h: -h.logw)
            X = np.array([h.x[:3] for h in hs])
            rad = 0.5 * np.sqrt(np.array([h.P[0, 0] + h.P[1, 1] + h.P[2, 2] for h in hs]) / 3)
            D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
            kept = []
            for i in range(len(hs)):
                if kept and np.any(D[i, kept] < rad[kept]):
                    continue
                kept.append(i)
            tr.hyps = [hs[i] for i in kept]

    def _update_tracklets(self, cam, t, dets, scores):
        c = self.cfg
        tls = self.tracklets[cam.id]
        used = set()
        d2tl = {}
        if tls:
            # batched CV prediction (2D, q = 4e4 px^2/s^3)
            q = 4e4
            dt = np.array([max(t - tl.t, 0.0) for tl in tls])[:, None, None]
            X = np.array([tl.x for tl in tls]); P = np.array([tl.P for tl in tls])
            X[:, :2] += dt[:, :, 0] * X[:, 2:]
            Ppp, Ppv, Pvv = P[:, :2, :2], P[:, :2, 2:], P[:, 2:, 2:]
            I2 = np.eye(2)
            nPpp = Ppp + dt * (P[:, 2:, :2] + Ppv) + dt**2 * Pvv + q * dt**3 / 3 * I2
            nPpv = Ppv + dt * Pvv + q * dt**2 / 2 * I2
            nPvv = Pvv + q * dt * I2
            P = np.concatenate([np.concatenate([nPpp, nPpv], 2), np.concatenate([np.transpose(nPpv, (0, 2, 1)), nPvv], 2)], 1)
            for i, tl in enumerate(tls):
                tl.x = X[i]; tl.P = P[i]; tl.t = max(tl.t, t)
        if tls and len(dets):
            S = P[:, :2, :2] + c.sigma_px**2 * np.eye(2)
            det = S[:, 0, 0] * S[:, 1, 1] - S[:, 0, 1] * S[:, 1, 0]
            Si = np.empty_like(S)
            Si[:, 0, 0] = S[:, 1, 1] / det; Si[:, 1, 1] = S[:, 0, 0] / det
            Si[:, 0, 1] = -S[:, 0, 1] / det; Si[:, 1, 0] = -S[:, 1, 0] / det
            r = dets[None, :, :] - X[:, None, :2]
            d2 = np.einsum('nmi,nij,nmj->nm', r, Si, r)
            dist = np.sqrt((r ** 2).sum(-1))
            ok = ((d2 < c.gate_chi2) | (dist < 4 * c.sigma_px)) & (dist < c.tracklet_gate_px)
            D = np.where(ok, d2, 1e6)
            ri, ci = linear_sum_assignment(D)
            for i, j in zip(ri, ci):
                if D[i, j] >= 1e6:
                    continue
                tl = tls[i]
                H = np.zeros((2, 4)); H[0, 0] = H[1, 1] = 1
                S = H @ tl.P @ H.T + c.sigma_px**2 * np.eye(2)
                K = tl.P @ H.T @ np.linalg.inv(S)
                tl.x = tl.x + K @ (dets[j] - tl.x[:2])
                tl.P = (np.eye(4) - K @ H) @ tl.P
                tl.hist.append((t, dets[j][0], dets[j][1], float(scores[j])))
                if len(tl.hist) > 30:
                    tl.hist.pop(0)
                tl.hits += 1
                tl.ray_last = None
                used.add(j)
                d2tl[j] = tl
        for j in range(len(dets)):
            if j in used:
                continue
            P = np.diag([c.sigma_px**2] * 2 + [300.0**2] * 2)
            tl = Tracklet2D(cam, np.array([dets[j][0], dets[j][1], 0.0, 0.0]), P, t, [(t, dets[j][0], dets[j][1], float(scores[j]))])
            tls.append(tl); d2tl[j] = tl
        self.tracklets[cam.id] = [tl for tl in tls if t - tl.hist[-1][0] < c.tracklet_timeout]
        return d2tl

    @staticmethod
    def _interp(tl, ts):
        h = tl.__dict__.get('_harr')
        if h is None or len(h) != len(tl.hist) or h[-1, 0] != tl.hist[-1][0]:
            h = np.array([(a, b, c_) for a, b, c_, _ in tl.hist]); tl._harr = h
        u = np.interp(ts, h[:, 0], h[:, 1])
        v = np.interp(ts, h[:, 0], h[:, 2])
        return np.stack([np.atleast_1d(u), np.atleast_1d(v)], axis=1)

    def _births(self, cam, t):
        c = self.cfg
        mine = [tl for tl in self.tracklets[cam.id] if tl.hits >= c.n_birth_multi]
        if not mine:
            return
        consumed = set()
        others = [(cid, tl) for cid, tls in self.tracklets.items() if cid != cam.id
                  for tl in tls if tl.hits >= c.n_birth_multi]
        # cache: is a tracklet already explained by an existing multi-view track? (ghost rule, computed once)
        expl = {}
        def explained(tl):
            if tl.id not in expl:
                expl[tl.id] = self._explained_elsewhere(tl, observable_only=True)
            return expl[tl.id]
        # vectorised single-frame epipolar pre-check against all other tracklets
        if others:
            O = np.array([o.cam.C for _, o in others])
            Dn = np.array([self._tl_ray(o) for _, o in others])
        for tl in mine:
            if tl.id in consumed:
                continue
            if c.births_from_all and getattr(tl, 'tried_fail', False):
                # exponential back-off for tracklets that keep failing (static clutter, already-tracked objects):
                # a newly appearing partner tracklet still pairs with them from its own side immediately
                wait = min(0.2 * 2 ** getattr(tl, 'fail_n', 0), c.birth_backoff_max) if c.birth_backoff_max > 0.2 else 0.2
                if t - getattr(tl, 'last_try', -1e9) < wait:
                    continue
            best = None
            if others:
                da = self._tl_ray(tl)
                w0 = cam.C - O                                   # closest distance between rays (vectorised)
                cr = np.cross(da, Dn)
                nrm = np.linalg.norm(cr, axis=1) + 1e-9
                dist = np.abs(np.einsum('ij,ij->i', w0, cr)) / nrm
                # depth along da of the closest point (approx) for an angular tolerance
                depth = np.clip(np.einsum('ij,ij->i', np.cross(Dn, cr), -w0) / nrm**2, 1.0, None)
                ang_tol = 4 * c.reproj_tol_px / cam.K[0, 0] + 0.01   # generous: async cameras
                cand = np.where(dist / depth < ang_tol)[0]
            else:
                cand = []
            tl_expl = c.births_from_all and explained(tl)
            for k in cand:
                cid, ot = others[k]
                if ot.id in consumed:
                    continue
                if tl_expl and explained(ot):
                    continue                                     # both already explained -> ghost of existing tracks
                res = self._pair_consistency(tl, ot)
                if res is not None and (best is None or res[0] < best[0]):
                    best = (res[0], ot, res[1])
            tl.last_try = t
            tl.tried_fail = best is None
            tl.fail_n = getattr(tl, 'fail_n', 0) + 1 if best is None else 0
            if best is not None:
                _, ot, members = best
                group = [tl, ot]
                X_now = self._triangulate_group(group, tl.hist[-1][0])
                for cid, o3 in others:
                    if o3.id in consumed or o3 is ot or o3.cam.id in {g.cam.id for g in group}:
                        continue
                    px, z = o3.cam.project(X_now)
                    if z > 0 and np.linalg.norm(px - self._interp(o3, [tl.hist[-1][0]])[0]) < c.reproj_tol_px:
                        group.append(o3)
                if c.births_from_all and (self._explained_3d(X_now) or all(explained(g) for g in group)):
                    for g in group:
                        g.hits = 1          # already tracked: wait before re-checking
                    continue
                heir = self._handover_candidate(group, X_now) if c.births_from_all else None
                own = self._owner_heir(group, X_now)
                if own == 'skip':
                    for g in group:
                        g.hits = 1
                    continue
                if own is not None:
                    heir = own
                if heir is None and c.heir_on_delete:
                    heir = self._stale_match(group[0], t, X=X_now)
                self._spawn_multi(group, t)
                if heir is None and c.reid_lr:
                    self._reid_start(self.tracks[-1], list(group), t)
                if heir is not None:
                    new = self.tracks.pop()          # transplant the fresh 3D state into the old identity
                    heir.hyps = new.hyps
                    heir.t = new.t
                    heir.multi_view = True
                    heir.cams_seen |= new.cams_seen
                    heir.last_hit_cam.update(new.last_hit_cam)
                    heir.last_hit = max(heir.last_hit, new.last_hit)
                    heir.banked = False; heir.cams_since_bank = set()
                    if all(x is not heir for x in self.tracks):
                        heir.llr = max(heir.llr, new.llr)
                        self.tracks.append(heir)
                for g in group:
                    consumed.add(g.id)
            # n_birth_single waits for a second camera to allow a multi-view birth; with one camera there is none
            # with one camera there is no second view to wait for: a tracklet whose CNN evidence alone reaches
            # confirm_llr (log-odds per hit clipped to +-2, as for tracks) is born after n_birth_multi hits
            elif c.single_view_birth and (tl.hits >= c.n_birth_single or (
                    len(self.cams) == 1 and c.single_cam_fast_birth and tl.hits >= c.n_birth_multi and
                    (not c.confirm_llr_birth_gate or
                     sum(float(np.clip(math.log(min(max(r[3], 1e-4), 1 - 1e-4) / (1 - min(max(r[3], 1e-4), 1 - 1e-4))), -2, 2))
                         for r in tl.hist) >= c.confirm_llr))) \
                    and not self._explained_elsewhere(tl):
                own = self._owner_heir([tl])
                if own == 'skip':
                    tl.hits = 1
                    continue
                if own is None and c.heir_on_delete:
                    own = self._stale_match(tl, t)
                self._spawn_single(tl, t)
                if own is None and c.reid_lr:
                    self._reid_start(self.tracks[-1], [tl], t)
                if own is not None:                       # identity carried by the tracklet survives
                    new = self.tracks.pop()
                    own.hyps = new.hyps; own.t = new.t
                    own.banked = True; own.cams_since_bank = {tl.cam.id}
                    own.last_hit = max(own.last_hit, new.last_hit); own.last_hit_cam[tl.cam.id] = new.last_hit
                    if all(x is not own for x in self.tracks):
                        own.llr = max(own.llr, new.llr); self.tracks.append(own)
                consumed.add(tl.id)
        for cid in self.tracklets:
            self.tracklets[cid] = [x for x in self.tracklets[cid] if x.id not in consumed]

    @staticmethod
    def _tl_ray(tl):
        r = getattr(tl, 'ray_last', None)
        if r is None:
            r = tl.cam.ray([tl.hist[-1][1], tl.hist[-1][2]])[0]
            tl.ray_last = r
        return r

    def _proj_cache(self, cam, observable_only):
        """Projected pixel positions of all (or only multi-view single-hyp) track hypotheses in a camera;
        cached per (camera, time, track count)."""
        key = (cam.id, self.t, len(self.tracks), observable_only)
        pc = self.__dict__.setdefault('_pc', {})
        if key in pc:
            return pc[key]
        if len(pc) > 64:
            pc.clear()
        pts = [h.x[:3] for tr in self.tracks if not observable_only or (len(tr.hyps) == 1 and tr.multi_view) for h in tr.hyps]
        if pts:
            px, z = cam.project(np.array(pts))
            px = px[z > 0]
        else:
            px = np.zeros((0, 2))
        pc[key] = px
        return px

    def _explained_elsewhere(self, tl, observable_only=False):
        """True if an existing track already projects onto this tracklet in its camera."""
        if not self.cfg.births_from_all:
            return False
        px = self._proj_cache(tl.cam, observable_only)
        if not len(px):
            return False
        p = np.array(tl.hist[-1][1:3])
        return bool((np.sqrt(((px - p) ** 2).sum(1)) < 4 * self.cfg.sigma_px + 3).any())

    def _update_dormant(self, before, keep, t):
        c = self.cfg
        if c.dormant_time <= 0:
            return
        alive = {id(x) for x in keep}          # deleted (not merged) tracks go dormant
        live_ids = {x.id for x in keep}
        for tr in before:
            if id(tr) not in alive and tr.confirmed and tr.id not in live_ids and c.heir_on_delete:
                y = self._delete_heir(tr, keep)
                if y is not None:
                    y.id = tr.id; y.born = min(y.born, tr.born); live_ids.add(tr.id)
                    continue
            if c.reid_2d and id(tr) not in alive and tr.confirmed and tr.id not in live_ids and not tr.multi_view \
                    and tr.last3d is None and tr.__dict__.get('view_hist'):
                self.dormant2d.append((t, tr)); continue
            if id(tr) not in alive and tr.confirmed and tr.multi_view and tr.id not in live_ids:
                if c.reid_lr and tr.last3d is not None:
                    ts, snap = tr.last3d
                elif len(tr.hyps) == 1 and not tr.banked:
                    snap = Hyp(tr.hyps[0].x.copy(), tr.hyps[0].P.copy(), 0.0); ts = tr.t
                elif tr.last3d is not None:
                    ts, snap = tr.last3d
                else:
                    continue
                tr.dormant_state = (ts, snap)
                self.dormant.append((t, tr))
        self.dormant = [(td, tr) for td, tr in self.dormant if t - td < c.dormant_time and tr.id not in live_ids]
        self.dormant2d = [(td, tr) for td, tr in self.dormant2d if t - tr.last_hit < c.dormant_time and tr.id not in live_ids]

    # ---- likelihood-ratio re-identification -------------------------------------------------
    def _reid_pool(self, t, exclude=None):
        c = self.cfg
        pool = []
        for tr in self.tracks:
            if tr is exclude or not tr.confirmed or tr.last3d is None:
                continue
            recent = sum(1 for tl_ in tr.last_hit_cam.values() if tr.t - tl_ <= c.rebank_after)
            if tr.range_observable and recent >= 2:
                continue                                   # healthy 3D track: not a re-ID candidate
            pool.append((tr, tr.last3d))
        for td, d in self.dormant:
            pool.append((d, d.dormant_state))
        pool = [(tr, st) for tr, st in pool if t - st[0] <= c.dormant_time]
        if c.reid_2d:
            have = {id(tr) for tr, _ in pool}
            for tr in self.tracks:
                if tr is exclude or not tr.confirmed or id(tr) in have or tr.last3d is not None:
                    continue
                if t - tr.last_hit > c.reid_2d_stale and tr.__dict__.get('view_hist'):
                    pool.append((tr, ('2d', tr.last_hit)))
            for td, d in self.dormant2d:
                if t - d.last_hit <= c.dormant_time and id(d) not in have:
                    pool.append((d, ('2d', d.last_hit)))
        return pool

    def _shadow_init_2d(self, tr, cam, t0, n_fit=12):
        """2D continuation hypothesis in one camera from the lost track's own recent image trajectory
        (least-squares position+velocity, then constant-velocity coasting with growing uncertainty)."""
        vh = tr.__dict__.get('view_hist', {}).get(cam.id)
        if not vh or len(vh) < 3:
            return None
        h = vh[-n_fit:]
        T = np.array([q[0] for q in h]); U = np.array([[q[1], q[2]] for q in h])
        tl = T[-1]; A = np.c_[np.ones(len(T)), T - tl]
        coef, *_ = np.linalg.lstsq(A, U, rcond=None)
        res = U - A @ coef
        s2 = max(float(np.mean(res ** 2)), 1.0) + self.cfg.sigma_px ** 2
        AtA_inv = np.linalg.inv(A.T @ A + 1e-9 * np.eye(2))
        P = np.zeros((4, 4))
        for k in range(2):
            P[np.ix_([k, k + 2], [k, k + 2])] = s2 * AtA_inv
        sh = dict(m=np.r_[coef[0], coef[1]], P=P + np.diag([4.0, 4.0, 25.0, 25.0]), t=float(tl), ll=0.0, q=4e4)
        if t0 > tl:
            F, Q = _cv_FQ(t0 - tl, sh['q'], dim=2)
            sh['m'] = F @ sh['m']; sh['P'] = F @ sh['P'] @ F.T + Q; sh['t'] = t0
        return sh

    def _shadow_init(self, cam, ts, snap, t0):
        """2D constant-velocity shadow filter in `cam` from a coasted 3D state (continuation hypothesis)."""
        x, P = self._ou_predict(snap, max(t0 - ts, 0.0))
        px, depth, J = cam.project_jac(x[:3])
        if depth <= 0:
            return None
        Jf = np.zeros((4, 6)); Jf[:2, :3] = J; Jf[2:, 3:] = J
        m = np.r_[px, J @ x[3:]]
        S = Jf @ P @ Jf.T + np.diag([4.0, 4.0, 25.0, 25.0])
        return dict(m=m, P=S, t=t0, ll=0.0, q=4e4)     # same manoeuvre model as the 'new object' filter

    @staticmethod
    def _shadow_step(sh, t, z, R):
        dt = t - sh['t']
        if dt > 0:
            F, Q = _cv_FQ(dt, sh['q'], dim=2)
            sh['m'] = F @ sh['m']; sh['P'] = F @ sh['P'] @ F.T + Q; sh['t'] = t
        sh['P'] = 0.5 * (sh['P'] + sh['P'].T)
        S = sh['P'][:2, :2] + R
        r = z - sh['m'][:2]
        sgn, logdet = np.linalg.slogdet(S)
        if sgn <= 0 or not np.isfinite(logdet):
            S = S + np.eye(2) * (abs(np.trace(S)) + 1.0); sgn, logdet = np.linalg.slogdet(S)
        Si = np.linalg.inv(S)
        ll = -0.5 * (r @ Si @ r) - 0.5 * (2 * math.log(2 * math.pi) + logdet)
        K = sh['P'][:, :2] @ Si
        IKH = np.eye(4); IKH[:, :2] -= K
        sh['m'] = sh['m'] + K @ r
        sh['P'] = IKH @ sh['P'] @ IKH.T + K @ R @ K.T                     # Joseph form (stays PSD)
        sh['ll'] += ll
        return ll

    def _reid_start(self, new, tls, t):
        """At a birth: open continuation-vs-new hypotheses against every stale/dormant confirmed track,
        scored on the birth tracklets' own histories (their frames are the commitment delay)."""
        c = self.cfg
        pool = self._reid_pool(t, exclude=new)
        if log.isEnabledFor(logging.DEBUG):
            allc = [(x.id, None if x.last3d is None else round(t - x.last3d[0], 1), x.range_observable) for x in self.tracks if x.confirmed and x is not new]
            log.debug('REID-START t=%.2f new %d pool %s confirmed %s dormant %s' % (t, new.id, [(x.id, st_[0] if isinstance(st_[0], str) else round(t - st_[0], 1)) for x, st_ in pool], allc, [(d.id, round(t - d.dormant_state[0], 1)) for _, d in self.dormant]))
        if not pool:
            return
        R = np.eye(2) * (c.sigma_px ** 2 + 4.0)
        st = dict(cands={}, new={}, n=0)
        for tl in tls:
            cam = tl.cam
            hist = tl.hist
            t0, z0 = hist[0][0], np.array(hist[0][1:3], float)
            # 'new object' hypothesis: first point uniform over the image, then a diffuse-velocity CV filter
            nw = dict(m=np.r_[z0, 0.0, 0.0], P=np.diag([R[0, 0], R[1, 1], 300.0 ** 2, 300.0 ** 2]), t=t0,
                      ll=-math.log(cam.w * cam.h), q=4e4)
            for h in hist[1:]:
                self._shadow_step(nw, h[0], np.array(h[1:3], float), R)
            st['new'][cam.id] = nw
            for tr, (ts, snap) in pool:
                if isinstance(ts, str):                       # 2D (image-plane) continuation hypothesis
                    sh = self._shadow_init_2d(tr, cam, t0)
                else:
                    sh = self._shadow_init(cam, ts, snap, t0)
                if sh is None:
                    continue
                for h in hist:
                    self._shadow_step(sh, h[0], np.array(h[1:3], float), R)
                st['cands'].setdefault(tr.id, dict(tr=tr, sh={}))['sh'][cam.id] = sh
        if st['cands']:
            new.reid = st
            self._reid_decide(new)

    def _reid_llrs(self, st):
        out = []
        for k, cd in st['cands'].items():
            llr = self.cfg.reid_prior + sum(sh['ll'] - st['new'][cid]['ll'] for cid, sh in cd['sh'].items() if cid in st['new'])
            out.append((llr, k, cd['tr']))
        out.sort(key=lambda z: -z[0])
        return out

    def _reid_decide(self, tr):
        c = self.cfg
        st = tr.reid
        L = self._reid_llrs(st)
        if not L:
            tr.reid = None; return
        best = L[0]; second = L[1][0] if len(L) > 1 else 0.0
        if log.isEnabledFor(logging.DEBUG):
            log.debug('REID t=%.2f trk %d n %d llrs %s' % (self.t, tr.id, st['n'], [(k, round(l, 1)) for l, k, _ in L]))
        commit = best[0] >= c.reid_commit and best[0] - max(second, 0.0) >= c.reid_llr_margin
        if commit and c.reid_strict:
            old_ = best[2]
            t_last = old_.last3d[0] if old_.last3d is not None else old_.last_hit
            # strict rules only where a wrong hand-over is possible: another confirmed object is inside the region
            # the lost track could have reached (coasted 3-sigma + 10 m). Alone in the sky, a reappearing track is ours.
            crowded = True
            if old_.last3d is not None:
                xo, Po = self._ou_predict(old_.last3d[1], max(self.t - old_.last3d[0], 0.0))
                rad = 3 * float(np.sqrt(np.linalg.eigvalsh(Po[:3, :3])[-1])) + 10.0
                crowded = any(o is not tr and o is not old_ and o.confirmed and o.id > 0 and len(o.hyps) == 1
                              and np.linalg.norm(o.best().x[:3] - xo[:3]) < rad for o in self.tracks)
            if crowded:
                # (1) the DATA must support continuation on its own, not just the prior
                if best[0] - c.reid_prior < c.reid_min_evidence:
                    commit = False
                # (2) after a long gap, a 3D identity is only re-acquired by a multi-camera (3D) track
                if self.t - t_last > c.reid_gap_3d and not tr.range_observable:
                    commit = False
        if commit:
            old = best[2]; oid = best[1]
            tr.confirmed = True
            self.dormant = [(td, d) for td, d in self.dormant if d is not old]
            self.dormant2d = [(td, d) for td, d in self.dormant2d if d is not old]
            if not tr.__dict__.get('view_hist') and old.__dict__.get('view_hist'): tr.view_hist = old.view_hist
            tr.id = oid; tr.born = min(tr.born, old.born)
            tr.cls_llr = max(tr.cls_llr, old.cls_llr); tr.cams_seen |= old.cams_seen
            tr.multi_view = tr.multi_view or old.multi_view           # eligible for dormancy / later re-ID
            if tr.last3d is None and old.last3d is not None: tr.last3d = old.last3d
            tr.llr = max(tr.llr, 3.0); tr.hits = max(tr.hits, 4)
            if any(x is old for x in self.tracks):                            # stale (possibly hijacked) track ends
                old.confirmed = False; old.llr = -100.0; old.id = -old.id     # removed at the next _manage
            tr.reid = None
            for o in self.tracks:                                            # candidate is taken
                if getattr(o, 'reid', None) and oid in o.reid['cands']:
                    del o.reid['cands'][oid]
        elif st['n'] >= c.reid_max_obs or best[0] < -c.reid_commit:
            tr.reid = None                                                   # resolved: a new object

    def _reid_update(self, tr, cam_id, t, z):
        st = tr.reid
        R = np.eye(2) * (self.cfg.sigma_px ** 2 + 4.0)
        if cam_id not in st['new']:
            # a camera that joins later: 'new object' predicted by the new track's own state,
            # continuation by each candidate's coasted state (lazily opened shadows)
            cam = self.cams[cam_id]
            h = tr.best()
            sn = self._shadow_init(cam, tr.t, Hyp(h.x.copy(), h.P.copy(), 0.0), t)
            if sn is None:
                return
            st['new'][cam_id] = sn
            for k, cd in st['cands'].items():
                old = cd['tr']
                if old.last3d is None and getattr(old, 'dormant_state', None) is None:
                    sh = self._shadow_init_2d(old, cam, t)
                    if sh is not None: cd['sh'][cam_id] = sh
                    continue
                ts, snap = old.dormant_state if getattr(old, 'dormant_state', None) and not any(x is old for x in self.tracks) else old.last3d
                sh = self._shadow_init(cam, ts, snap, t)
                if sh is not None:
                    cd['sh'][cam_id] = sh
        self._shadow_step(st['new'][cam_id], t, z, R)
        for cd in st['cands'].values():
            if cam_id in cd['sh']:
                self._shadow_step(cd['sh'][cam_id], t, z, R)
        st['n'] += 1
        self._reid_decide(tr)

    def _stale_match(self, tl, t, X=None):
        """Single-view birth vs. tracks whose 3D state is stale (lost lock / recently deleted): the unique
        one whose last trusted 3D state, coasted with the OU model, projects onto the new tracklet keeps its ID."""
        c = self.cfg
        cam = tl.cam
        z = np.array(tl.hist[-1][1:3], float)
        pool = []
        for tr in self.tracks:
            if not tr.confirmed or tr.last3d is None:
                continue
            recent = sum(1 for tl_ in tr.last_hit_cam.values() if tr.t - tl_ <= c.rebank_after)
            if tr.range_observable and recent >= 2:
                continue
            pool.append((tr, tr.last3d))
        for td, d in self.dormant:
            pool.append((d, d.dormant_state))
        hits = []; near = 0
        for tr, (ts, snap) in pool:
            if t - ts > c.dormant_time:
                continue
            x, P = self._ou_predict(snap, max(t - ts, 0.0))
            sd = float(np.sqrt(np.linalg.eigvalsh(P[:3, :3])[-1]))
            if sd > c.stale_max_std_crowded:
                continue
            if sd > c.stale_max_std:
                # wide prediction: only allowed when no other confirmed object could be inside it
                if any(o is not tr and o.confirmed and np.linalg.norm(o.best().x[:3] - x[:3]) < 3 * sd + 5.0
                       for o in self.tracks):
                    continue
            if X is not None:
                r3 = X - x[:3]
                d2 = r3 @ np.linalg.solve(P[:3, :3] + np.eye(3) * 0.25, r3)
                if d2 < 11.34: hits.append(tr)
                if d2 < 4 * 11.34: near += 1
                continue
            px, depth, J = cam.project_jac(x[:3])
            if depth <= 0:
                continue
            S = J @ P[:3, :3] @ J.T + np.eye(2) * (c.sigma_px ** 2 + 4.0)
            r = z - px
            d2 = r @ np.linalg.solve(S, r)
            if d2 < 9.21: hits.append(tr)
            if d2 < 4 * 9.21: near += 1
        if len(hits) != 1 or near > 1:
            return None
        # another live, healthy confirmed track right there -> ambiguous, do not hand over
        Xc = X
        for o in self.tracks:
            if o is hits[0] or not o.confirmed or not o.range_observable:
                continue
            if Xc is not None and np.linalg.norm(o.best().x[:3] - Xc) < 3 * c.explained_radius:
                return None
            if Xc is None:
                pz = cam.project(o.best().x[:3][None])
                if pz[1][0] > 0 and np.linalg.norm(pz[0][0] - z) < 30:
                    return None
        tr = hits[0]
        for k, (td, d) in enumerate(self.dormant):
            if d is tr:
                self.dormant.pop(k); break
        return tr

    def _delete_heir(self, tr, keep):
        """Unique younger live track whose latest pixels continue the deleted track's latest pixels
        in every camera both saw recently (and agree in at least one)."""
        lp = tr.__dict__.get('last_px', {})
        rec = {cid: v for cid, v in lp.items() if v[0] >= tr.last_hit - 1.0}
        cands = []
        for y in keep:
            if y.born <= tr.born or y.id == tr.id:
                continue
            ylp = y.__dict__.get('last_px', {})
            agree = clash = 0
            for cid, (tc, uc) in rec.items():
                if cid not in ylp or abs(ylp[cid][0] - tc) > 1.0:
                    continue
                gate = 4 * self.cfg.sigma_px + 3 + 40.0 * abs(ylp[cid][0] - tc)
                if np.linalg.norm(ylp[cid][1] - uc) < gate:
                    agree += 1
                else:
                    clash += 1
            if agree and not clash:
                cands.append(y)
        if log.isEnabledFor(logging.DEBUG):
            log.debug('HEIR t=%.2f del %d rec %s cands %s live %s' % (self.t, tr.id, {k: (round(v[0], 2), v[1].round(0).tolist()) for k, v in rec.items()},
                  [y.id for y in cands], [(y.id, round(y.born, 1), {k: (round(v[0], 2), v[1].round(0).tolist()) for k, v in y.__dict__.get('last_px', {}).items()}) for y in keep if y.confirmed]))
        return cands[0] if len(cands) == 1 else None

    def _ou_predict(self, h, dt):
        """Coast a dormant state with a mean-reverting (Ornstein-Uhlenbeck) velocity: displacement saturates at
        v*tau, velocity uncertainty relaxes to the stationary spread (v_max/2)^2 per axis."""
        c = self.cfg
        tau = c.dormant_tau
        a = math.exp(-dt / tau)
        g = tau * (1 - a)
        x = h.x.copy(); x[:3] = h.x[:3] + g * h.x[3:]; x[3:] = a * h.x[3:]
        sv2 = (c.v_max / 2) ** 2
        Pp = h.P[:3, :3] + g * (h.P[:3, 3:] + h.P[3:, :3]) + g * g * h.P[3:, 3:]
        # position diffusion of the OU process (exact): 2 sv2 tau^2 [dt/tau - 2(1-a)/1 + (1-a^2)/2] / tau ... use exact form
        q = sv2 * tau * tau * (2 * dt / tau - 3 + 4 * a - a * a)
        Pp = Pp + max(q, 0.0) * np.eye(3)
        P = np.zeros((6, 6)); P[:3, :3] = Pp
        P[3:, 3:] = a * a * h.P[3:, 3:] + sv2 * (1 - a * a) * np.eye(3)
        return x, P

    def _prune_dormant(self, t):
        c = self.cfg
        keep = []
        for td, d in self.dormant:
            ts, dh = d.dormant_state
            _, P = self._ou_predict(dh, max(t - ts, 0.0))
            if t - td < c.dormant_time and float(np.sqrt(np.linalg.eigvalsh(P[:3, :3])[-1])) < c.dormant_max_std:
                keep.append((td, d))
        self.dormant = keep

    def _inherit_dormant(self, tr):
        """Re-identification: a new 3D birth takes the ID of a recently lost track if it is the clear best match
        (Mahalanobis gate + best/second-best margin, i.e. a 1-to-N assignment with a 'new ID' option)."""
        c = self.cfg
        if c.dormant_time <= 0 or not self.dormant:
            return
        self._prune_dormant(tr.t)
        h = tr.hyps[0]
        scored = []
        for td, d in self.dormant:
            ts, dh = d.dormant_state
            x, P = self._ou_predict(dh, max(tr.t - ts, 0.0))
            r = h.x[:3] - x[:3]
            S = P[:3, :3] + h.P[:3, :3]
            scored.append((float(r @ np.linalg.solve(S, r)), d))
        scored.sort(key=lambda z: z[0])
        if not scored or scored[0][0] > c.merge_chi2:
            return
        if len(scored) > 1 and scored[1][0] - scored[0][0] < c.reid_chi2_margin:
            return                                   # ambiguous -> new ID
        d = scored[0][1]
        tr.id = d.id; tr.hits = max(tr.hits, d.hits); tr.cls_llr = max(tr.cls_llr, d.cls_llr)
        tr.confirmed = True; tr.llr = max(tr.llr, d.llr * 0.5)
        self.dormant = [(td, x) for td, x in self.dormant if x is not d]

    def _owner_heir(self, group, X=None):
        """Identity carried by tracklets: if a group tracklet was feeding confirmed track X, the birth is X.
        If X is currently healthy (3D, recently hit) the birth is a duplicate -> 'skip'."""
        if not self.cfg.tracklet_identity:
            return None
        owners = [g.owner for g in group if g.owner is not None]
        if not owners:
            return None
        oid = max(sorted(set(owners)), key=owners.count)        # ties -> oldest identity
        for tr in self.tracks:
            if tr.id == oid:
                recent = sum(1 for tl in tr.last_hit_cam.values() if tr.t - tl <= self.cfg.rebank_after)
                if tr.range_observable and recent >= 2:
                    return 'skip'                              # owner already tracks this point
                return tr                                      # owner lost/drifted: re-seed it from the tracklets
        for k, (td, d) in enumerate(self.dormant):          # deleted recently: revive the identity
            if d.id == oid:
                self.dormant.pop(k)
                return d
        return None

    def _handover_candidate(self, group, X):
        """An existing track whose 3D range is unresolved/stale but which projects onto one of the
        birth's tracklets in that camera is the same object: it keeps its identity."""
        best = None
        dbg = log.isEnabledFor(logging.DEBUG)
        for tr in self.tracks:
            if dbg and tr.confirmed:
                info = []
                for g in group:
                    p = np.array(g.hist[-1][1:3])
                    ds_ = [float(np.linalg.norm(g.cam.project(h.x[:3][None])[0][0] - p)) for h in tr.hyps]
                    info.append((g.cam.id, round(min(ds_), 1)))
                log.debug('HO-DEBUG t=%.2f track %d nh %d obs %s banked %s since %s collapsed_ago %.1f dists %s' % (self.t, tr.id, len(tr.hyps), tr.range_observable, tr.banked, tr.cams_since_bank, tr.t - tr.collapsed_at, info))
            if tr.range_observable and np.linalg.norm(tr.best().x[:3] - X) < self.cfg.explained_radius:
                continue
            recent = sum(1 for tl in tr.last_hit_cam.values() if tr.t - tl <= self.cfg.rebank_after)
            healthy = tr.range_observable if self.cfg.obs_cov_mode else recent >= 2
            if len(tr.hyps) == 1 and tr.multi_view and healthy and tr.t - tr.collapsed_at > 2.0:
                continue                      # currently multi-camera supported 3D track: a different object
            for g in group:
                p = np.array(g.hist[-1][1:3])
                if any((lambda pz: pz[1][0] > 0 and np.linalg.norm(pz[0][0] - p) < 4 * self.cfg.sigma_px + 3)(g.cam.project(h.x[:3][None]))
                       for h in tr.hyps):
                    if best is None or tr.hits > best.hits:
                        best = tr
                    break
        return best

    def _explained_3d(self, X):
        for tr in self.tracks:
            if len(tr.hyps) != 1:
                continue
            h = tr.hyps[0]
            d = X - h.x[:3]
            S = h.P[:3, :3] + np.eye(3) * 0.25
            if d @ np.linalg.solve(S, d) < self.cfg.merge_chi2 or np.linalg.norm(d) < self.cfg.explained_radius:
                return True
        return False

    def _pair_consistency(self, a, b):
        """Mean reprojection error of a and b over their overlapping history (vectorised)."""
        c = self.cfg
        ta = np.array([h[0] for h in a.hist])
        tb = np.array([h[0] for h in b.hist])
        lo, hi = max(ta[0], tb[0]), min(ta[-1], tb[-1])
        ts = ta[(ta >= lo - 0.05) & (ta <= hi + 0.05)]
        if len(ts) < 2:
            return None
        ts = ts[-6:]
        pa = self._interp(a, ts)
        pb = self._interp(b, ts)
        da = a.cam.ray(pa); db = b.cam.ray(pb)                      # (k,3) unit rays
        w0 = a.cam.C - b.cam.C
        bdot = np.einsum('ij,ij->i', da, db)
        d_ = da @ w0; e_ = db @ w0
        den = np.maximum(1 - bdot ** 2, 1e-9)
        sa = (bdot * e_ - d_) / den                                 # depth along a
        sb = (e_ - bdot * d_) / den                                 # depth along b
        if np.any(sa < c.min_depth) or np.any(sb < c.min_depth) or np.any(sa > c.max_depth * 1.5) or np.any(sb > c.max_depth * 1.5):
            return None
        X = 0.5 * ((a.cam.C + sa[:, None] * da) + (b.cam.C + sb[:, None] * db))
        ea = np.linalg.norm(a.cam.project(X)[0] - pa, axis=1)
        eb = np.linalg.norm(b.cam.project(X)[0] - pb, axis=1)
        e = float(np.mean(np.maximum(ea, eb)))
        if e > c.reproj_tol_px:
            return None
        if len(X) >= 2:
            sp = np.linalg.norm(np.diff(X, axis=0), axis=1) / np.maximum(np.diff(ts), 1e-3)
            if np.median(sp) > c.v_max * 1.5:
                return None
        return e, ts

    def _triangulate_group(self, group, t):
        dirs, origins = [], []
        for g in group:
            p = self._interp(g, [t])[0]
            dirs.append(g.cam.ray(p)[0])
            origins.append(g.cam.C)
        return closest_point_rays(origins, dirs)[0]

    def _spawn_multi(self, group, t):
        c = self.cfg
        t1 = max(g.hist[-1][0] for g in group)
        t0 = max(min(g.hist[0][0] for g in group), t1 - 0.3)
        X1 = self._triangulate_group(group, t1)
        X0 = self._triangulate_group(group, t0)
        v = (X1 - X0) / max(t1 - t0, 1e-3)
        if np.linalg.norm(v) > c.v_max:
            v = v / np.linalg.norm(v) * c.v_max
        # Fisher information of the triangulation
        info = np.zeros((3, 3))
        for g in group:
            _, z, J = g.cam.project_jac(X1)
            info += J.T @ J / (c.sigma_px**2 + 1.0)
        Pp = np.linalg.inv(info + 1e-6 * np.eye(3))
        Pv = Pp * 2 / max(t1 - t0, 0.05) ** 2 + np.eye(3) * 2.0**2
        P = np.zeros((6, 6)); P[:3, :3] = Pp; P[3:, 3:] = Pv
        x = np.r_[X1, v]
        tr = Track3D([Hyp(x, P)], t1, born=t, last_hit=t1)
        tr.cams_seen = {g.cam.id for g in group}
        tr.last_hit_cam = {g.cam.id: g.hist[-1][0] for g in group}
        tr.obs_window = c.obs_window
        tr.obs_max_std = c.obs_max_std
        tr.obs_max_std = c.obs_max_std
        tr.obs_cov_mode = c.obs_cov_mode
        self._inherit_dormant(tr)
        tr.multi_view = True
        tr.hits = 0                      # must earn confirmation from its own post-birth updates
        tr.llr = 2.0 + 1.0 * len(group)
        s = np.mean([h[3] for g in group for h in g.hist])
        s = float(np.clip(s, 1e-3, 1 - 1e-3))
        tr.cls_llr = float(np.clip(math.log(s / (1 - s)) * min(tr.hits, 10) / 3, -10, 10))
        F, Q = _cv_FQ(t - t1, c.q_acc) if t > t1 else (np.eye(6), np.zeros((6, 6)))
        tr.hyps[0].x = F @ x
        tr.hyps[0].P = F @ P @ F.T + Q
        tr.t = t
        self.tracks.append(tr)

    def _spawn_single(self, tl, t):
        c = self.cfg
        cam = tl.cam
        p = tl.hist[-1]
        ray = cam.ray([p[1], p[2]])[0]
        f = cam.K[0, 0]
        ang_rate = tl.x[2:] / f  # rad/s approx
        rho = np.linspace(1 / c.max_depth, 1 / c.min_depth, c.n_depth_hyp)
        depths = 1 / rho
        spacing = np.gradient(depths)
        hyps = []
        # tangent basis
        e1 = np.cross(ray, [0, 0, 1.0]); e1 /= np.linalg.norm(e1) + 1e-12
        e2 = np.cross(ray, e1)
        Rwc = cam.R.T
        for d, sp in zip(depths, spacing):
            X = cam.C + d * ray
            # tangential velocity from pixel motion, radial unknown
            vc = np.array([tl.x[2] / f * d, tl.x[3] / f * d, 0.0])
            v = Rwc @ vc
            s_perp = d * c.sigma_px * 2 / f + 0.05
            s_rad = abs(sp) * 0.6
            Pp = s_perp**2 * (np.eye(3) - np.outer(ray, ray)) + s_rad**2 * np.outer(ray, ray)
            s_vt = d * math.sqrt(tl.P[2, 2]) / f + 1.0
            Pv = s_vt**2 * (np.eye(3) - np.outer(ray, ray)) + (c.v_max / 2) ** 2 * np.outer(ray, ray)
            P = np.zeros((6, 6)); P[:3, :3] = Pp; P[3:, 3:] = Pv
            hyps.append(Hyp(np.r_[X, v], P, 0.0))
        tr = Track3D(hyps, p[0], born=t, last_hit=p[0])
        tr.cams_seen = {cam.id}
        tr.last_hit_cam = {cam.id: p[0]}
        tr.obs_window = c.obs_window
        tr.obs_max_std = c.obs_max_std
        tr.obs_cov_mode = c.obs_cov_mode
        tr.hits = tl.hits
        tr.llr = 3.0
        s = float(np.clip(np.mean([h[3] for h in tl.hist]), 1e-3, 1 - 1e-3))
        tr.cls_llr = float(np.clip(math.log(s / (1 - s)) * min(tl.hits, 10) / 3, -10, 10))
        self.tracks.append(tr)
        self._predict(t)

    def _manage(self, t, full=True):
        c = self.cfg
        keep = []
        before = list(self.tracks)
        for tr in self.tracks:
            if c.reid_lr and tr.confirmed and len(tr.hyps) == 1 and tr.range_observable:
                rec = sum(1 for tl_ in tr.last_hit_cam.values() if tr.t - tl_ <= 0.5)
                if rec >= 2:                                  # freshest trusted (multi-camera) 3D state
                    h = tr.hyps[0]; tr.last3d = (tr.t, Hyp(h.x.copy(), h.P.copy(), 0.0))
            self._maybe_rebank(tr, t)
            if c.ground_gate:
                below = [h.x[2] + 3 * math.sqrt(max(h.P[2, 2], 0)) < c.ground_z - c.ground_margin for h in tr.hyps]
                if any(below) and not all(below):
                    tr.hyps = [h for h, b in zip(tr.hyps, below) if not b]       # single-view depth bank: drop underground ranges
                elif all(below) and tr.range_observable:
                    tr.__dict__.setdefault('under_since', t)
                    if t - tr.under_since > 0.5:
                        if log.isEnabledFor(logging.DEBUG): log.debug('DEL-DEBUG t=%.2f id %d why underground' % (t, tr.id))
                        continue
                else:
                    tr.__dict__.pop('under_since', None)
            # one camera: motion evidence alone builds slowly (bearings only); the CNN's evidence for this track
            # (cls_llr, the same log-likelihood-ratio units) counts towards confirmation too, positive part only
            ev = tr.llr + (max(tr.cls_llr, 0.0) if c.cnn_confirm and len(self.cams) == 1 else 0.0)
            if not tr.confirmed and ev >= c.confirm_llr and tr.hits >= 4:
                tr.confirmed = True
            age = t - tr.last_hit
            why = None
            if tr.confirmed and age > c.delete_time_confirmed: why = 'age'
            elif not tr.confirmed and age > c.delete_time_tentative: why = 'age_tent'
            elif tr.llr < -6: why = 'llr'
            elif len(tr.hyps) == 1 and np.sqrt(np.trace(tr.hyps[0].P[:3, :3]) / 3) > c.max_pos_std: why = 'std'
            if why:
                if tr.confirmed and log.isEnabledFor(logging.DEBUG):
                    log.debug('DEL-DEBUG t=%.2f id %d why %s nh %d llr %.1f age %.2f' % (t, tr.id, why, len(tr.hyps), tr.llr, age))
                continue
            keep.append(tr)
        # merge duplicates (same target born twice)
        self._update_dormant(before, keep, t)
        lm = self.__dict__.get('_last_merge', -1e9)
        if not full or t - lm < 0.1:
            self.tracks = keep
            return
        self._last_merge = t
        keep.sort(key=lambda tr: (-int(tr.range_observable), -int(tr.confirmed), -tr.hits))
        out = []
        out_pos = []
        for tr in keep:
            dup = False
            if out_pos:
                bp = np.array([h.x[:3] for h in (tr.hyps if not tr.range_observable else [tr.best()])])
                dmin = np.min(np.linalg.norm(np.array(out_pos)[:, None, :] - bp[None], axis=2), axis=1)
                near = [o for o, dm in zip(out, dmin) if dm < 30.0]
            else:
                near = []
            for o in near:
                ob = o.best()
                for h in (tr.hyps if not tr.range_observable else [tr.best()]):
                    d = h.x[:3] - ob.x[:3]
                    S = h.P[:3, :3] + ob.P[:3, :3]
                    close = d @ np.linalg.solve(S, d) < c.merge_chi2 or np.linalg.norm(d) < c.merge_radius
                    if close and np.linalg.norm(h.x[3:] - ob.x[3:]) < 8:
                        dup = True
                        break
                if dup and c.codetect_guard:
                    key = (min(tr.id, o.id), max(tr.id, o.id))
                    if t - self.__dict__.get('_codet', {}).get(key, -1e9) < c.codetect_window:
                        dup = False
                if dup:
                    if log.isEnabledFor(logging.DEBUG) and tr.confirmed:
                        log.debug('MERGE t=%.2f %d into %d dist %.2f m' % (t, tr.id, o.id, float(np.linalg.norm(tr.best().x[:3] - o.best().x[:3]))))
                    if tr.confirmed and (tr.born < o.born or not o.confirmed):
                        o.id = tr.id                          # merged duplicates keep the oldest identity
                        o.born = min(o.born, tr.born); o.confirmed = True
                    o.cams_seen |= tr.cams_seen
                    o.multi_view = o.multi_view or tr.multi_view
                    o.hits = max(o.hits, tr.hits)
                    o.cls_llr = max(o.cls_llr, tr.cls_llr)
                    break
            if not dup:
                out.append(tr)
                out_pos.append(tr.best().x[:3])
        self.tracks = out

    def _maybe_rebank(self, tr, t):
        """Observability loss: a 3D track supported by only one camera for a while has an unconstrained
        range; turn it back into an inverse-depth hypothesis bank along that camera's ray so that the
        other cameras can re-acquire it (instead of spawning a duplicate)."""
        c = self.cfg
        if len(tr.hyps) != 1 or not tr.multi_view or not tr.last_hit_cam:
            return
        recent = sorted(tr.last_hit_cam.items(), key=lambda kv: -kv[1])
        if c.obs_cov_mode:
            if float(np.sqrt(np.linalg.eigvalsh(tr.hyps[0].P[:3, :3])[-1])) < c.rebank_std:
                return
        elif len(recent) >= 2 and t - recent[1][1] <= c.rebank_after:
            return
        cam = self.cams[recent[0][0]]
        h = tr.hyps[0]
        v = h.x[:3] - cam.C
        d = float(np.linalg.norm(v))
        if d < 1e-6:
            return
        ray = v / d
        s_ray = float(np.sqrt(ray @ h.P[:3, :3] @ ray))
        if s_ray < c.rebank_std:
            return
        lo = max(c.min_depth, d - 3 * s_ray); hi = min(c.max_depth, d + 3 * s_ray)
        rho = np.linspace(1 / hi, 1 / lo, c.n_depth_hyp)
        depths = 1 / rho
        sp = np.abs(np.gradient(depths)) if len(depths) > 1 else np.array([s_ray])
        if not (c.reid_lr and tr.last3d is not None):
            tr.last3d = (tr.t, Hyp(h.x.copy(), h.P.copy(), 0.0))
        tr.banked = True
        tr.cams_since_bank = {cam.id}
        P_perp = (np.eye(3) - np.outer(ray, ray))
        vt = P_perp @ h.x[3:]
        hyps = []
        for dd, spi in zip(depths, sp):
            Pp = (dd / d) ** 2 * (P_perp @ h.P[:3, :3] @ P_perp) + (0.6 * spi) ** 2 * np.outer(ray, ray) + 1e-3 * np.eye(3)
            Pv = (dd / d) ** 2 * (P_perp @ h.P[3:, 3:] @ P_perp) + (c.v_max / 2) ** 2 * np.outer(ray, ray) + 0.25 * np.eye(3)
            P = np.zeros((6, 6)); P[:3, :3] = Pp; P[3:, 3:] = Pv
            hyps.append(Hyp(np.r_[cam.C + dd * ray, vt * dd / d], P, 0.0))
        tr.hyps = hyps

    # ------------------------------------------------------------------------------
    def outputs(self, confirmed_only=True, observable_only=False):
        """observable_only: drop single-view tracks whose range is still a hypothesis bank
        (they remain available as bearing-only tracks, e.g. for a UI warning)."""
        c = self.cfg
        res = []
        for tr in self.tracks:
            if confirmed_only and not tr.confirmed:
                continue
            if observable_only and not tr.range_observable:
                continue
            m, P = tr.estimate()
            b = tr.best()
            pos = b.x[:3].copy() if not tr.range_observable else m[:3]
            vel = b.x[3:].copy()
            o = dict(id=tr.id, pos=pos, vel=vel, cov=P[:3, :3], n_hyp=len(tr.hyps),
                     range_observable=tr.range_observable, drone_logodds=tr.cls_llr, multi_view=tr.multi_view)
            # derived, human-readable quantities (world frame assumed z-up, metres, seconds)
            o['speed_mps'] = float(np.linalg.norm(vel))
            o['ground_speed_mps'] = float(np.linalg.norm(vel[:2]))
            o['climb_rate_mps'] = float(vel[2])
            o['heading_deg'] = float(np.degrees(np.arctan2(vel[0], vel[1])) % 360)   # 0 = +y axis, clockwise
            o['altitude_m'] = float(pos[2] - c.ground_z)            # height above the site's ground level
            # calibration floor: errors from camera calibration do not average out over frames, so add the
            # single-frame triangulation covariance with each seeing camera's calibration residual as noise
            Pf = None
            if tr.range_observable:
                Info = np.zeros((3, 3)); nseen = 0
                for cid, tl in tr.last_hit_cam.items():
                    if self.t - tl > 0.5: continue
                    cam = self.cams[cid]; px_, z_, J = cam.project_jac(pos)
                    if z_ <= 0: continue
                    sb = getattr(cam, 'calib_sigma_px', 1.0)
                    Info += J.T @ J / (sb ** 2); nseen += 1
                if nseen >= 2:
                    try: Pf = np.linalg.inv(Info + 1e-9 * np.eye(3))
                    except np.linalg.LinAlgError: Pf = None
            if Pf is not None:
                o['cov'] = P[:3, :3] + Pf
            o['pos_sigma_m'] = float(np.sqrt(max(np.linalg.eigvalsh(o['cov'])[-1], 0.0)))
            o['vel_sigma_mps'] = float(np.sqrt(max(np.linalg.eigvalsh(P[3:, 3:])[-1], 0.0))) if P.shape[0] >= 6 else None
            o['age_s'] = float(self.t - tr.born)
            o['seen_by'] = sorted(cid for cid, tl in tr.last_hit_cam.items() if self.t - tl <= 0.5)
            per = {}
            for cid, cam in self.cams.items():
                d = pos - cam.C
                px, z = cam.project(pos[None])
                ray = cam.R @ d
                per[cid] = dict(distance_m=float(np.linalg.norm(d)) if tr.range_observable else None,
                                azimuth_deg=float(np.degrees(np.arctan2(ray[0], ray[2]))),     # camera frame
                                elevation_deg=float(np.degrees(np.arctan2(-ray[1], np.hypot(ray[0], ray[2])))),
                                pixel=px[0].tolist() if z[0] > 0 else None,
                                in_view=bool(cam.in_view(px, z)[0]))
            o['per_camera'] = per
            o['nearest_camera'] = (min(per, key=lambda k: per[k]['distance_m']) if tr.range_observable else None)
            res.append(o)
        return res
