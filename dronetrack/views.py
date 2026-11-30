"""Operator map view (top-down, metric, north-up) rendered with OpenCV, used for previews and the demo UI.

It shows:
- a 10 m grid with metre labels, 50 m range rings around the site centre, a scale bar and a north arrow;
- cameras: position, field-of-view wedge, health colour (ok / swaying / needs recalibration / offline);
- coverage: area seen by >= 2 cameras (green tint); weak triangulation geometry (< 10 deg) is hatched;
- zones: polygons (restricted / asset / ignore) with an altitude band; per track, distance to the nearest zone
  boundary and time to entry at the current velocity;
- tracks:
  - 3D tracks: ID, tier colour, 95 % uncertainty ellipse, 30 s trail, velocity arrow with 5 s prediction;
    altitude, speed and range to each camera in a label;
  - single-camera tracks: a bearing ray, never a point;
- optional RTK ground truth trail (evaluation only).
"""
import numpy as np
import cv2

TIER_COL = {'DRONE': (0, 0, 255), 'possible_drone': (0, 140, 255), 'flying_object': (0, 220, 255),
            'unconfirmed_object': (200, 200, 0), 'ground_object': (150, 150, 150), 'thrown_object': (180, 120, 200),
            'balloon_object': (200, 120, 255), 'landed_object': (120, 120, 255), 'fast_aircraft': (255, 255, 255), None: (255, 200, 0)}
TIER_COL.update({'WATCH': (0, 190, 255), 'flying_object': (0, 220, 255), 'possible_drone': (0, 140, 255), 'DRONE': (0, 0, 255), 'DRONE_single': (0, 0, 255)})
QUIET = {'ground_object', 'thrown_object', 'background_clutter'}   # balloons stay visible: a steadily climbing
                                                                     # drone can look like one until it levels off       # shown small and grey, no label


def track_style(tier, hide_quiet=False):
    """(colour, label?, visible?) for a track in any operator view. People / cars / balls / balloons are known
    non-threats: drawn small and grey without a label (or hidden), so the operator's eye goes to flying objects."""
    if tier in QUIET:
        return (120, 120, 120), False, not hide_quiet
    return TIER_COL.get(tier, TIER_COL[None]), True, True


HEALTH_COL = {'ok': (0, 200, 0), 'swaying': (0, 200, 255), 'recal': (0, 0, 255), 'offline': (110, 110, 110)}


class OpView:
    def __init__(self, cams, extent=None, size=720, zones=(), grid_m=10.0, ring_m=50.0, max_range=150.0, ground_z=0.0):
        self.ground_z = ground_z
        self.cams = list(cams); self.size = size; self.zones = list(zones); self.grid = grid_m; self.ring = ring_m
        C = np.array([c.C[:2] for c in self.cams])
        if extent is None:
            lo, hi = C.min(0) - 40, C.max(0) + 40
        else:
            lo, hi = np.array(extent[0], float), np.array(extent[1], float)
        span = max(hi - lo); self.lo = (lo + hi) / 2 - span / 2; self.span = span
        self.sc = (size - 60) / span; self.centre = C.mean(0)
        self.trails, self.gt_trail = {}, []
        self.max_range = max_range
        self._static = self._draw_static()

    def m2p(self, xy):
        return (int(30 + (xy[0] - self.lo[0]) * self.sc), int(self.size - 30 - (xy[1] - self.lo[1]) * self.sc))

    def _visible_from(self, cam, X):
        px, z = cam.project(X)
        return cam.in_view(px, z) & (np.linalg.norm(X - cam.C, axis=-1) < self.max_range)

    def _draw_static(self, alt=10.0):
        alt = self.ground_z + alt
        S = self.size; img = np.full((S, S, 3), 24, np.uint8)
        # coverage (>=2 cameras at a typical drone altitude) and weak-geometry hatching
        n = 90
        xs = self.lo[0] + (np.arange(n) + 0.5) / n * self.span; ys = self.lo[1] + (np.arange(n) + 0.5) / n * self.span
        XX, YY = np.meshgrid(xs, ys); P = np.stack([XX.ravel(), YY.ravel(), np.full(XX.size, alt)], 1)
        V = np.array([self._visible_from(c, P) for c in self.cams])
        best = np.zeros(len(P))
        for i in range(len(self.cams)):
            for j in range(i + 1, len(self.cams)):
                a = P - self.cams[i].C; b = P - self.cams[j].C
                ang = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), -1, 1)))
                best = np.where(V[i] & V[j], np.maximum(best, np.minimum(ang, 180 - ang)), best)
        nv = V.sum(0); cell = self.span / n
        ov = img.copy()
        for k in range(len(P)):
            if nv[k] >= 2:
                p0 = self.m2p(P[k, :2] - cell / 2); p1 = self.m2p(P[k, :2] + cell / 2)
                col = (40, 70, 40) if best[k] >= 10 else (40, 50, 70)
                cv2.rectangle(ov, (p0[0], p1[1]), (p1[0], p0[1]), col, -1)
        img = cv2.addWeighted(ov, 0.8, img, 0.2, 0)
        # grid + labels
        g0 = np.floor(self.lo / self.grid) * self.grid
        for x in np.arange(g0[0], self.lo[0] + self.span + 1, self.grid):
            p = self.m2p((x, self.lo[1])); cv2.line(img, (p[0], 0), (p[0], S), (55, 55, 55), 1)
            if int(round(x)) % int(self.grid * 5) == 0: cv2.putText(img, f'{x:.0f}m', (p[0] + 2, S - 14), 0, 0.35, (150, 150, 150), 1, cv2.LINE_AA)
        for y in np.arange(g0[1], self.lo[1] + self.span + 1, self.grid):
            p = self.m2p((self.lo[0], y)); cv2.line(img, (0, p[1]), (S, p[1]), (55, 55, 55), 1)
            if int(round(y)) % int(self.grid * 5) == 0: cv2.putText(img, f'{y:.0f}m', (2, p[1] - 2), 0, 0.35, (150, 150, 150), 1, cv2.LINE_AA)
        # range rings around the site centre
        c = self.m2p(self.centre)
        for r in np.arange(self.ring, self.span, self.ring):
            cv2.circle(img, c, int(r * self.sc), (90, 90, 90), 1, cv2.LINE_AA)
            cv2.putText(img, f'{r:.0f} m', (c[0] + int(r * self.sc) + 2, c[1]), 0, 0.35, (130, 130, 130), 1, cv2.LINE_AA)
        # zones
        for z in self.zones:
            pts = np.array([self.m2p(p) for p in z['poly']], np.int32)
            col = {'restricted': (0, 0, 200), 'asset': (200, 120, 0), 'ignore': (100, 100, 100)}.get(z['kind'], (200, 200, 200))
            ov = img.copy(); cv2.fillPoly(ov, [pts], col); img = cv2.addWeighted(ov, 0.18, img, 0.82, 0)
            cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)
            cv2.putText(img, f"{z['name']} ({z['alt'][0]:.0f}-{z['alt'][1]:.0f} m)", tuple(pts.min(0) + [3, 14]), 0, 0.42, col, 1, cv2.LINE_AA)
        # scale bar + north arrow
        L = int(self.ring * self.sc); cv2.line(img, (S - 30 - L, S - 40), (S - 30, S - 40), (220, 220, 220), 2)
        cv2.putText(img, f'{self.ring:.0f} m', (S - 30 - L, S - 46), 0, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.arrowedLine(img, (S - 25, 60), (S - 25, 25), (220, 220, 220), 2, tipLength=0.35); cv2.putText(img, 'N', (S - 31, 75), 0, 0.5, (220, 220, 220), 1)
        return img

    def _cams_layer(self, img, health):
        for c in self.cams:
            p = self.m2p(c.C); col = HEALTH_COL.get(health.get(c.id, 'ok'), (0, 200, 0))
            fwd = c.R[2]; hf = np.degrees(np.arctan2(c.w / 2, c.K[0, 0]))
            az = np.arctan2(fwd[1], fwd[0])
            for s_ in (-1, 1):
                a = az + s_ * np.radians(hf)
                q = c.C[:2] + 60 * np.array([np.cos(a), np.sin(a)]); cv2.line(img, p, self.m2p(q), col, 1, cv2.LINE_AA)
            cv2.circle(img, p, 6, col, -1); cv2.putText(img, f'cam{c.id}', (p[0] + 8, p[1] - 6), 0, 0.45, (230, 230, 230), 1, cv2.LINE_AA)

    def _zone_info(self, pos, vel):
        best = None
        for z in self.zones:
            if z['kind'] == 'ignore': continue
            poly = np.array(z['poly'], np.float32)
            d = -cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(pos[0]), float(pos[1])), True)   # >0 outside
            h = pos[2] - self.ground_z
            inside = d <= 0 and z['alt'][0] <= h <= z['alt'][1]
            tte = None
            if not inside and np.linalg.norm(vel[:2]) > 0.3:
                for k in range(1, 61):                                   # time to entry, straight-line, <= 30 s
                    q = pos + vel * k * 0.5
                    if cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(q[0]), float(q[1])), False) >= 0 and z['alt'][0] <= q[2] - self.ground_z <= z['alt'][1]:
                        tte = k * 0.5; break
            cand = (0.0 if inside else max(d, 0.0), z['name'], inside, tte)
            if best is None or cand[0] < best[0]: best = cand
        return best

    def render(self, outputs, tiers=None, health=None, gt=None, t=None, title='', colors=None):
        """colors: optional {track id: BGR} so the map uses the same colour as the boxes in the camera views."""
        colors = colors or {}
        img = self._static.copy(); tiers = tiers or {}; health = health or {}
        self._cams_layer(img, health)
        if gt is not None:
            self.gt_trail.append(np.asarray(gt)[:2]); tr = self.gt_trail[-150:]
            for a, b in zip(tr[:-1], tr[1:]): cv2.line(img, self.m2p(a), self.m2p(b), (255, 255, 255), 1, cv2.LINE_AA)
        lines = []
        for o in outputs:
            tier = tiers.get(o['id']); col, labelled, visible = track_style(tier, getattr(self, 'hide_quiet', False))
            if labelled and o['id'] in colors: col = colors[o['id']]
            if not visible: continue
            if not labelled and o['range_observable']:
                cv2.circle(img, self.m2p(o['pos']), 3, col, -1); continue
            if not o['range_observable']:
                cid = o['seen_by'][0] if o['seen_by'] else None
                cam = next((c for c in self.cams if c.id == cid), None)
                if cam is not None:
                    d = o['pos'] - cam.C; d = d / (np.linalg.norm(d) + 1e-9)
                    bc = colors.get(o['id'], (0, 255, 255))          # bearing-only: yellow, as in the camera views
                    cv2.line(img, self.m2p(cam.C), self.m2p(cam.C + self.max_range * d), bc, 1, cv2.LINE_AA)
                    cv2.putText(img, f"ID{o['id']} bearing only", self.m2p(cam.C + 40 * d), 0, 0.4, bc, 1, cv2.LINE_AA)
                continue
            pos, vel = o['pos'], o['vel']; p = self.m2p(pos)
            self.trails.setdefault(o['id'], []).append(pos[:2].copy()); tr = self.trails[o['id']][-450:]
            for a, b in zip(tr[:-1], tr[1:]): cv2.line(img, self.m2p(a), self.m2p(b), col, 2, cv2.LINE_AA)
            Pc = o['cov'][:2, :2]; w, V = np.linalg.eigh(Pc + 1e-6 * np.eye(2)); k95 = np.sqrt(5.99)
            ax = (max(int(k95 * np.sqrt(w[1]) * self.sc), 2), max(int(k95 * np.sqrt(w[0]) * self.sc), 2))
            ang = -np.degrees(np.arctan2(V[1, 1], V[0, 1]))
            cv2.ellipse(img, p, ax, ang, 0, 360, col, 1, cv2.LINE_AA)
            cv2.circle(img, p, 4, col, -1)
            q = self.m2p(pos[:2] + vel[:2] * 5.0); cv2.arrowedLine(img, p, q, col, 1, cv2.LINE_AA, tipLength=0.2)
            zi = self._zone_info(pos, vel) if self.zones else None
            lab = f"ID{o['id']} {o['altitude_m']:.0f}m alt {o['speed_mps']:.1f}m/s"
            cv2.putText(img, lab, (p[0] + 8, p[1] + 14), 0, 0.42, col, 1, cv2.LINE_AA)
            rng = ' '.join(f"c{k}:{v['distance_m']:.0f}m" for k, v in o['per_camera'].items() if v['distance_m'] is not None)
            ztxt = ''
            if zi:
                ztxt = (f"INSIDE {zi[1]}" if zi[2] else f"{zi[0]:.0f} m to {zi[1]}" + (f", entry in {zi[3]:.1f}s" if zi[3] else ''))
            lines.append((col, f"ID{o['id']} [{tier or 'track'}] pos ({pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f}) m  +-{o['pos_sigma_m']:.2f} m  "
                               f"{o['speed_mps']:.1f} m/s hdg {o['heading_deg']:.0f}  seen by {o['seen_by']}"))
            lines.append((col, f"     ranges {rng}  {ztxt}"))
        # header / info box
        cv2.rectangle(img, (0, 0), (self.size, 22 + 16 * min(len(lines), 8)), (20, 20, 20), -1)
        cv2.putText(img, f'{title}  t={t:.1f}s' if t is not None else title, (6, 15), 0, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
        for k, (col, s_) in enumerate(lines[:8]):
            cv2.putText(img, s_, (6, 31 + 16 * k), 0, 0.38, col, 1, cv2.LINE_AA)
        return img


# ----------------------------------------------------------------------------------------------------------
# Zone wireframes in the camera images, and a simple 3D wireframe operator view
# ----------------------------------------------------------------------------------------------------------
ZONE_COL = {'restricted': (0, 0, 230), 'asset': (230, 140, 0), 'ignore': (130, 130, 130)}


def zone_edges(z, ground_z):
    """3D line segments of a zone prism (polygon x altitude band)."""
    P = np.array(z['poly'], float); lo, hi = ground_z + z['alt'][0], ground_z + min(z['alt'][1], z.get('display_top', 25.0))
    segs = []
    n = len(P)
    for k in range(n):
        a, b = P[k], P[(k + 1) % n]
        segs += [((a[0], a[1], lo), (b[0], b[1], lo)), ((a[0], a[1], hi), (b[0], b[1], hi)), ((a[0], a[1], lo), (a[0], a[1], hi))]
    return segs


def _project_seg(cam, A, B, K=None, dist=None, n=24, margin=0.25):
    """Project a 3D segment into a camera (sampled, so lens distortion bends it correctly). Points behind the
    camera or far outside the image are dropped BEFORE distortion (the lens model diverges outside the FOV).
    Returns a list of contiguous pixel runs."""
    X = np.linspace(A, B, n)
    Xc = (X - cam.C) @ cam.R.T
    z = Xc[:, 2]
    u = cam.K[0, 0] * Xc[:, 0] / np.maximum(z, 1e-6) + cam.K[0, 2]
    v = cam.K[1, 1] * Xc[:, 1] / np.maximum(z, 1e-6) + cam.K[1, 2]
    ok = (z > 0.5) & (u > -margin * cam.w) & (u < (1 + margin) * cam.w) & (v > -margin * cam.h) & (v < (1 + margin) * cam.h)
    runs, cur = [], []
    for k in range(n):
        if ok[k]: cur.append(k)
        elif cur: runs.append(cur); cur = []
    if cur: runs.append(cur)
    out = []
    for r in runs:
        if len(r) < 2: continue
        Xr = X[r]
        if K is not None and dist is not None:
            rv, _ = cv2.Rodrigues(cam.R)
            px, _ = cv2.projectPoints(Xr.reshape(-1, 1, 3), rv, -cam.R @ cam.C, K, dist)
            out.append(px.reshape(-1, 2))
        else:
            out.append(np.c_[u[r], v[r]])
    return out


def draw_zones_on_image(img, cam, zones, ground_z, scale, K=None, dist=None):
    """Overlay zone wireframes on a camera image (img is the displayed frame, scale = display/original px)."""
    for z in zones:
        col = ZONE_COL.get(z['kind'], (200, 200, 200))
        for A, B in zone_edges(z, ground_z):
            for px in _project_seg(cam, np.array(A), np.array(B), K, dist):
                pts = np.round(px * scale).astype(np.int32)
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
    return img


class View3D:
    """Orbiting perspective wireframe view of the site: ground grid, zones, cameras with frustums, tracks with
    altitude drop-lines and trails."""

    def __init__(self, cams, zones=(), ground_z=0.0, centre=None, size=(640, 440), radius=None, elev_deg=28.0,
                 orbit_deg_per_s=6.0, extent=None):
        from .camera import Camera, look_at
        self.cams, self.zones, self.gz = list(cams), list(zones), ground_z
        self.W, self.H = size
        C = np.array([c.C for c in self.cams])
        self.centre = np.r_[C[:, :2].mean(0), ground_z] if centre is None else np.asarray(centre, float)
        self.extent = extent if extent is not None else (C[:, :2].min(0) - 30, C[:, :2].max(0) + 30)
        self.radius = radius or 1.6 * float(np.max(np.ptp(C[:, :2], axis=0)) + 40)
        self.elev = np.radians(elev_deg); self.orbit = np.radians(orbit_deg_per_s)
        f = 0.9 * self.W
        self.K = np.array([[f, 0, self.W / 2], [0, f, self.H / 2], [0, 0, 1.0]])
        self._Camera, self._look_at = Camera, look_at
        self.trails = {}; self.gt_trail = []

    def _vcam(self, t):
        a = 0.7 + self.orbit * (t or 0.0)
        eye = self.centre + self.radius * np.array([np.cos(a) * np.cos(self.elev), np.sin(a) * np.cos(self.elev), np.sin(self.elev)])
        return self._Camera(-1, self.K, self._look_at(eye, self.centre + [0, 0, 8.0]), eye, self.W, self.H)

    def _line(self, img, vc, A, B, col, th=1):
        for px in _project_seg(vc, np.asarray(A, float), np.asarray(B, float), n=8, margin=1.0):
            cv2.polylines(img, [np.int32(px).reshape(-1, 1, 2)], False, col, th, cv2.LINE_AA)

    def render(self, outputs, t=None, gt=None, title='3D view', tiers=None, colors=None):
        tiers = tiers or {}; colors = colors or {}
        img = np.full((self.H, self.W, 3), 18, np.uint8); vc = self._vcam(t)
        (x0, y0), (x1, y1) = self.extent
        for x in np.arange(np.floor(x0 / 10) * 10, x1 + 1, 10):
            self._line(img, vc, (x, y0, self.gz), (x, y1, self.gz), (50, 50, 50))
        for y in np.arange(np.floor(y0 / 10) * 10, y1 + 1, 10):
            self._line(img, vc, (x0, y, self.gz), (x1, y, self.gz), (50, 50, 50))
        for z in self.zones:
            col = ZONE_COL.get(z['kind'], (200, 200, 200))
            for A, B in zone_edges(z, self.gz):
                self._line(img, vc, A, B, col, 1)
        for c in self.cams:                                  # camera + short frustum
            corners = [(0, 0), (c.w, 0), (c.w, c.h), (0, c.h)]
            Ki = np.linalg.inv(c.K); far = []
            for u, v in corners:
                r = c.R.T @ (Ki @ np.array([u, v, 1.0])); far.append(c.C + 18 * r / np.linalg.norm(r))
            for k in range(4):
                self._line(img, vc, c.C, far[k], (0, 170, 0)); self._line(img, vc, far[k], far[(k + 1) % 4], (0, 170, 0))
            p, z_ = vc.project(c.C[None])
            if z_[0] > 0: cv2.putText(img, f'cam{c.id}', tuple(np.int32(p[0]) + [4, -4]), 0, 0.4, (0, 220, 0), 1, cv2.LINE_AA)
        if gt is not None:
            self.gt_trail.append(np.asarray(gt, float)); tr = self.gt_trail[-150:]
            for a, b in zip(tr[:-1], tr[1:]): self._line(img, vc, a, b, (230, 230, 230))
        for o in outputs:
            if not o['range_observable']:
                continue
            col, labelled, visible = track_style(tiers.get(o['id']), getattr(self, 'hide_quiet', False))
            if not visible: continue
            col = (255, 200, 0) if labelled and tiers.get(o['id']) in (None, 'unconfirmed_object') else col; pos = o['pos']
            if labelled and o['id'] in colors: col = colors[o['id']]
            self.trails.setdefault(o['id'], []).append(pos.copy()); tr = self.trails[o['id']][-450:]
            for a, b in zip(tr[:-1], tr[1:]): self._line(img, vc, a, b, col, 2)
            self._line(img, vc, pos, (pos[0], pos[1], self.gz), (120, 120, 120))       # altitude drop-line
            self._line(img, vc, pos, pos + o['vel'] * 5.0, col, 1)                      # 5 s prediction
            p, z_ = vc.project(pos[None])
            if z_[0] > 0 and labelled:
                q = tuple(np.int32(p[0])); cv2.circle(img, q, 4, col, -1)
                cv2.putText(img, f"ID{o['id']} {o['altitude_m']:.0f}m", (q[0] + 6, q[1] - 6), 0, 0.42, col, 1, cv2.LINE_AA)
        cv2.putText(img, title, (8, 18), 0, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        return img


def skyline(grey, smooth=31):
    """Per-column image row where the sky ends (commissioning, one frame). Sky = smooth, low-texture region
    connected to the top edge. Used to tell 'below the skyline' (terrain, vegetation) from 'against the sky'
    without assuming flat ground."""
    g = cv2.GaussianBlur(grey, (5, 5), 0).astype(np.float32)
    tex = cv2.blur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (9, 9))
    smooth_px = (tex < np.percentile(tex, 50)).astype(np.uint8)
    n, lab = cv2.connectedComponents(smooth_px)
    top = set(np.unique(lab[0][smooth_px[0] > 0]))
    sky = np.isin(lab, list(top - {0}))
    H, W = grey.shape
    rows = np.array([np.max(np.where(sky[:, x])[0]) if sky[:, x].any() else 0 for x in range(W)], float)
    from scipy.ndimage import median_filter
    return median_filter(rows, size=smooth, mode='nearest')
