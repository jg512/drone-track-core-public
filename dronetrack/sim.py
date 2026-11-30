"""Synthetic multi-camera drone scenario generator with realistic nuisances:
unsynchronised cameras with different frame rates, timestamp jitter, calibration error,
range-dependent detection probability, pixel noise, clutter and birds (distractors)."""
from __future__ import annotations
import numpy as np
from .camera import Camera, look_at


def _rotvec(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def make_trajectory(rng, T, dt, box, vmax, kind="drone"):
    n = int(T / dt) + 1
    lo, hi = box
    p = rng.uniform(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo))
    v = rng.normal(0, 1, 3)
    v[2] *= 0.3
    v = v / np.linalg.norm(v) * rng.uniform(0.3, 0.8) * vmax
    P = np.zeros((n, 3))
    tau = 3.0 if kind == "drone" else 1.0
    sig = 3.0 if kind == "drone" else 5.0
    hover = 0.0
    for i in range(n):
        P[i] = p
        if kind == "drone" and hover <= 0 and rng.random() < dt / 20:
            hover = rng.uniform(1, 4)
        if hover > 0:
            hover -= dt
            v *= np.exp(-dt / 0.5)
        a = -v / tau + rng.normal(0, sig, 3) * np.sqrt(2 / tau) / np.sqrt(dt) * 0.5
        a[2] *= 0.4
        c = (lo + hi) / 2
        out = (p - lo) < 0.1 * (hi - lo)
        a += np.where(out, 2.0, 0) * np.sign(c - p) * (p < c)
        out = (hi - p) < 0.1 * (hi - lo)
        a += np.where(out, 2.0, 0) * np.sign(c - p) * (p > c)
        v = v + a * dt
        sp = np.linalg.norm(v)
        if sp > vmax:
            v *= vmax / sp
        if kind == "drone" and hover <= 0 and sp < 0.3 * vmax:
            v += a * dt * 2
        p = p + v * dt
    return P


def make_waypoint_trajectory(rng, T, dt, box, vmax, kind="drone"):
    """Independent generator (not the filter's motion model): fly between random waypoints with a
    bounded acceleration, loiter (hover / slow circle) at some of them, sharp turns at arrival."""
    n = int(T / dt) + 1
    lo, hi = box
    p = rng.uniform(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo)); v = np.zeros(3)
    P = np.zeros((n, 3))
    amax = rng.uniform(4, 9) if kind == "drone" else rng.uniform(6, 14)
    wp = rng.uniform(lo, hi); loiter = 0.0; ang = 0.0; vcruise = rng.uniform(0.4, 1.0) * vmax
    for i in range(n):
        P[i] = p
        if loiter > 0:
            loiter -= dt; ang += dt * 0.8
            target_v = np.array([np.cos(ang), np.sin(ang), 0]) * 2.0
        else:
            d = wp - p; dist = np.linalg.norm(d)
            if dist < 3.0:
                wp = rng.uniform(lo, hi); vcruise = rng.uniform(0.3, 1.0) * vmax
                if kind == "drone" and rng.random() < 0.4: loiter = rng.uniform(2, 8)
                d = wp - p; dist = np.linalg.norm(d)
            target_v = d / max(dist, 1e-6) * min(vcruise, 0.8 * dist)
            if kind == "bird":
                target_v = target_v + rng.normal(0, 3.0, 3) * np.array([1, 1, 0.5])
        dv = target_v - v; nd = np.linalg.norm(dv)
        if nd > amax * dt: dv *= amax * dt / nd
        v = v + dv; p = p + v * dt
    return P


class Scenario:
    def __init__(self, n_cams=4, n_drones=3, n_birds=2, T=60.0, seed=0, radius=120.0,
                 box=((-60, -60, 10), (60, 60, 80)), fps_choices=(25, 30), res=(1920, 1080),
                 hfov_deg=60.0, px_noise=1.0, clutter=2.0, pd=0.9, jitter=0.001,
                 calib_rot_deg=0.03, calib_pos=0.05, time_offset_err=0.003,
                 drone_size=0.5, bird_size=0.4, min_px=2.0, drone_score=(5, 2), bird_score=(2, 3),
                 cam_layout="ring", traj="ou", noise="gauss", burst_frac=0.0, burst_len=1.0, static_clutter=0):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.T = T
        self.gt_dt = 0.01
        box = (np.array(box[0], float), np.array(box[1], float))
        self.box = box
        gen = make_waypoint_trajectory if traj == "waypoint" else make_trajectory
        self.drones = [gen(rng, T, self.gt_dt, box, 15.0, "drone") for _ in range(n_drones)]
        self.birds = [gen(rng, T, self.gt_dt, box, 12.0, "bird") for _ in range(n_birds)]
        W, H = res
        f = (W / 2) / np.tan(np.deg2rad(hfov_deg) / 2)
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        self.true_cams, self.cams = [], []
        centre = (box[0] + box[1]) / 2
        for i in range(n_cams):
            if cam_layout == "ring":
                ang = 2 * np.pi * i / max(n_cams, 1) + rng.uniform(-0.3, 0.3)
                C = np.array([radius * np.cos(ang), radius * np.sin(ang), rng.uniform(1.5, 6)])
            else:  # cluster: all cameras within a 20m patch (short baselines)
                C = np.array([radius + rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(1.5, 6)])
            R = look_at(C, centre + rng.normal(0, 5, 3))
            fps = rng.choice(fps_choices)
            t0 = rng.uniform(0, 1 / fps)
            off = rng.uniform(-0.5, 0.5)  # camera clock offset (true)
            tc = Camera(i, K, R, C, W, H, time_offset=off)
            tc.fps, tc.t0 = fps, t0
            self.true_cams.append(tc)
            # tracker's (imperfect) calibration
            Rn = _rotvec(rng.normal(0, np.deg2rad(calib_rot_deg), 3)) @ R
            Cn = C + rng.normal(0, calib_pos, 3)
            self.cams.append(Camera(i, K, Rn, Cn, W, H, time_offset=off + rng.normal(0, time_offset_err)))
        self.kw = dict(noise=noise, burst_frac=burst_frac, burst_len=burst_len, static_clutter=static_clutter, px_noise=px_noise, clutter=clutter, pd=pd, jitter=jitter, drone_size=drone_size,
                       bird_size=bird_size, min_px=min_px, drone_score=drone_score, bird_score=bird_score)

    def gt_at(self, t, birds=False):
        i = np.clip(t / self.gt_dt, 0, len(self.drones[0]) - 1 if self.drones else 0)
        i0 = int(np.floor(i)); i1 = min(i0 + 1, int(self.T / self.gt_dt)); a = i - i0
        src = self.birds if birds else self.drones
        return np.array([(1 - a) * P[i0] + a * P[i1] for P in src]).reshape(-1, 3)

    def frames(self):
        """Yields (cam_id, t_cam, dets(M,2), scores(M,), labels(M,)) sorted by world time.
        labels: >=0 drone index, -1 clutter, -2-k bird k."""
        k = self.kw
        rng = self.rng
        evs = []
        for cam in self.true_cams:
            t = cam.t0
            while t < self.T:
                evs.append((t, cam.id))
                t += 1 / cam.fps
        evs.sort()
        burst = {c.id: False for c in self.true_cams}; last = {c.id: None for c in self.true_cams}
        statics = {c.id: rng.uniform([0, 0], [c.w, c.h], size=(k['static_clutter'], 2)) for c in self.true_cams}
        for tw, cid in evs:
            cam = self.true_cams[cid]
            dets, scores, labels = [], [], []
            if k['burst_frac'] > 0:
                dt = 0.0 if last[cid] is None else tw - last[cid]; last[cid] = tw
                p_exit = 1 - np.exp(-dt / k['burst_len'])
                p_enter = 1 - np.exp(-dt * k['burst_frac'] / (k['burst_len'] * (1 - k['burst_frac'])))
                burst[cid] = (rng.random() >= p_exit) if burst[cid] else (rng.random() < p_enter)
            for q in statics[cid]:
                if rng.random() < 0.8:
                    dets.append(q + rng.normal(0, 0.5, 2)); scores.append(rng.beta(2, 3)); labels.append(-1)
            for group, size, sc, lab0 in ((self.gt_at(tw), k['drone_size'], k['drone_score'], 0),
                                          (self.gt_at(tw, True), k['bird_size'], k['bird_score'], -2)):
                if len(group) == 0:
                    continue
                px, z = cam.project(group)
                for j in range(len(group)):
                    if not cam.in_view(px[j], z[j]):
                        continue
                    size_px = size * cam.K[0, 0] / z[j]
                    pd = k['pd'] * np.clip((size_px - 0.5 * k['min_px']) / (0.5 * k['min_px']), 0, 1)
                    if rng.random() > pd or (lab0 == 0 and burst[cid]):
                        continue
                    nz = rng.standard_t(3, 2) * k['px_noise'] * 0.6 if k['noise'] == 't' else rng.normal(0, k['px_noise'], 2)
                    dets.append(px[j] + nz)
                    scores.append(rng.beta(*sc))
                    labels.append(j if lab0 == 0 else -2 - j)
            for _ in range(rng.poisson(k['clutter'])):
                dets.append(rng.uniform([0, 0], [cam.w, cam.h]))
                scores.append(rng.beta(1.5, 4))
                labels.append(-1)
            t_cam = tw - cam.time_offset + rng.normal(0, k['jitter'])
            yield cid, t_cam, np.array(dets).reshape(-1, 2), np.array(scores), np.array(labels), tw
