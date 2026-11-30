"""Plots for reports, notebooks and demo videos: 2D site map, 3D scene, camera overlays, detector internals.

matplotlib is optional (``pip install dronetrack[notebook]``) and imported only inside the functions; nothing
uses ``pyplot`` global state, so this works headless. Each drawing function takes an ``ax`` and draws into it.

What the rings mean
    * dashed ring: the zone's ``near_m`` buffer, the area where the behaviour layer counts dwell / loitering;
    * dotted rings: how far an object gets in N seconds at a reference speed ("30 s at 10 m/s"), i.e. the warning
      time a track at that distance would leave;
    * a track that is approaching a zone gets its own ring at closing speed x ETA window.
  Rings show geometry and time, not risk. Risk scores and recommendations belong in the operator application.

Coordinates: world x to the right (east), y up (north), z up; ``ground_z`` is the site's ground height.
``altitude_m`` of a track is already above ground. A one-camera track has no range: it is drawn as a bearing ray
from its camera, never as a point.
"""
from __future__ import annotations

import numpy as np

from .behaviour import WorldZone, ImageZone, _signed_distance

__all__ = ['ZONE_STYLE', 'LEVEL_COLOUR', 'buffer_polygon', 'cov_ellipse', 'fov_wedge', 'bearing_ray', 'zone_prism',
           'site_map', 'draw_tracks', 'draw_events', 'scene_3d', 'camera_overlay', 'dashboard', 'animate',
           'detector_stages', 'new_figure']

ZONE_STYLE = {  # face colour, edge colour, label
    'restricted': ('#D62728', '#D62728', 'restricted zone'),
    'asset': ('#FF8C00', '#FF8C00', 'protected asset'),
    'warning': ('#F2C200', '#C9A000', 'warning zone'),
    'ignore': ('#888888', '#666666', 'ignored area'),
}
LEVEL_COLOUR = {'DRONE': '#D62728', 'DRONE_single': '#D62728', 'possible_drone': '#FF7F0E', 'WATCH': '#F2C200',
                'flying_object': '#1F77B4', 'unconfirmed_object': '#7F7F7F', None: '#7F7F7F'}
QUIET_LEVELS = {'ground_object', 'thrown_object', 'background_clutter', 'landed_object'}
EVENT_MARK = {'entered': ('v', 'entered'), 'left': ('^', 'left'), 'loitering': ('o', 'loitering'),
              'approaching': ('>', 'approaching'), 'receding': ('<', 'moving away'), 'track_lost': ('x', 'track lost'),
              'reacquired': ('P', 'picked up again')}
_TAB10 = ['#1f77b4', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#ff7f0e', '#d62728', '#7f7f7f']


def id_colour(tid):
    return _TAB10[int(tid) % len(_TAB10)]


def new_figure(w=10, h=6, dpi=100):
    """A Figure with an Agg canvas (no pyplot)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(w, h), dpi=dpi)
    FigureCanvasAgg(fig)
    return fig


# ------------------------------------------------------------------------------------------------ geometry
def buffer_polygon(poly, d, n_arc=12):
    """Outward offset of a polygon by d metres (rounded corners). Exact for convex polygons; for concave ones it is
    the offset of the convex hull (an upper bound of the true buffer)."""
    P = np.asarray(poly, float)
    if d <= 0:
        return P.copy()
    from scipy.spatial import ConvexHull
    P = P[ConvexHull(P).vertices]                       # counter-clockwise
    out = []
    n = len(P)
    for k in range(n):
        a, b, c = P[k - 1], P[k], P[(k + 1) % n]
        e0, e1 = b - a, c - b
        n0 = np.array([e0[1], -e0[0]]) / np.linalg.norm(e0)   # outward normal for CCW
        n1 = np.array([e1[1], -e1[0]]) / np.linalg.norm(e1)
        a0, a1 = np.arctan2(n0[1], n0[0]), np.arctan2(n1[1], n1[0])
        if a1 < a0:
            a1 += 2 * np.pi
        for th in np.linspace(a0, a1, n_arc):
            out.append(b + d * np.array([np.cos(th), np.sin(th)]))
    return np.array(out)


def cov_ellipse(cov2, n_sigma=2.0, n=48):
    """(n, 2) outline of the n-sigma ellipse of a 2x2 covariance, centred at 0."""
    w, V = np.linalg.eigh(np.asarray(cov2, float))
    th = np.linspace(0, 2 * np.pi, n)
    return (V @ (n_sigma * np.sqrt(np.maximum(w, 0))[:, None] * np.vstack([np.cos(th), np.sin(th)]))).T


def _cam_axes(cam):
    fwd = cam.R[2]; right = cam.R[0]
    return fwd, right


def fov_wedge(cam, range_m=60.0, n=16):
    """(n+1, 2) map polygon of the camera's horizontal field of view (projected onto the ground plane)."""
    hfov = 2 * np.arctan(cam.w / (2 * cam.K[0, 0]))
    fwd = cam.R[2][:2]
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.array([0.0, 1.0])
    yaw = np.arctan2(fwd[1], fwd[0])
    th = np.linspace(yaw - hfov / 2, yaw + hfov / 2, n)
    return np.vstack([cam.C[:2], cam.C[:2] + range_m * np.c_[np.cos(th), np.sin(th)]])


def bearing_ray(cam, pixel, length_m=80.0):
    """(2, 3) segment from the camera along the ray through a pixel."""
    d = cam.ray(np.asarray(pixel, float))[0]
    return np.vstack([cam.C, cam.C + length_m * d])


def zone_prism(zone, ground_z, top_m=40.0):
    """List of (4, 3) quads (side walls) plus top and bottom polygons of a world zone."""
    P = np.asarray(zone.polygon, float)
    lo = ground_z + getattr(zone, 'min_altitude_m', 0.0)
    hi = ground_z + (top_m if zone.max_altitude_m is None else min(zone.max_altitude_m, top_m))
    walls = [np.array([[*P[k], lo], [*P[(k + 1) % len(P)], lo], [*P[(k + 1) % len(P)], hi], [*P[k], hi]])
             for k in range(len(P))]
    bottom = np.c_[P, np.full(len(P), lo)]; top = np.c_[P, np.full(len(P), hi)]
    return walls, bottom, top


# ------------------------------------------------------------------------------------------------ 2D map
def site_map(ax, cameras, zones=(), extent=None, fov_range_m=60.0, eta_rings_s=(30, 60), ring_speed_mps=10.0,
             grid=True, legend=True):
    """Top-down site map: cameras and fields of view, zones, near-zone buffer and warning-time rings."""
    from matplotlib.patches import Polygon
    handles = {}
    for c in cameras:
        w = fov_wedge(c, fov_range_m)
        ax.add_patch(Polygon(w, closed=True, fc='#9ecae1', ec='none', alpha=0.15, zorder=1))
        h = ax.plot(*c.C[:2], marker='s', ms=7, color='#08519c', zorder=5, ls='none')[0]
        ax.annotate(f'cam {c.id}', c.C[:2], xytext=(4, 4), textcoords='offset points', fontsize=8, color='#08519c')
        handles['camera (field of view shaded)'] = h
    for z in zones:
        if not isinstance(z, WorldZone):
            continue
        fc, ec, lab = ZONE_STYLE.get(z.kind, ZONE_STYLE['restricted'])
        P = np.asarray(z.polygon, float)
        handles[lab] = ax.add_patch(Polygon(P, closed=True, fc=fc, ec=ec, alpha=0.25, lw=2, zorder=2))
        ax.add_patch(Polygon(P, closed=True, fc='none', ec=ec, lw=2, zorder=3))
        cx, cy = P.mean(0)
        top = '' if z.max_altitude_m is None else f'\nup to {z.max_altitude_m:.0f} m'
        ax.text(cx, cy, z.name + top, ha='center', va='center', fontsize=8, weight='bold', color=ec, zorder=6)
        if z.near_m > 0:
            B = buffer_polygon(P, z.near_m)
            handles[f'near ring (dwell / loiter counted)'] = ax.add_patch(
                Polygon(B, closed=True, fc='none', ec=ec, lw=1.2, ls='--', alpha=0.8, zorder=2))
        if z.kind in ('restricted', 'asset'):
            for s in eta_rings_s:
                B = buffer_polygon(P, ring_speed_mps * s)
                ax.add_patch(Polygon(B, closed=True, fc='none', ec=ec, lw=0.8, ls=':', alpha=0.7, zorder=2))
                k = int(np.argmax(B[:, 1]))
                ax.text(B[k, 0], B[k, 1], f'{s:.0f} s at {ring_speed_mps:.0f} m/s', fontsize=6.5, color=ec, clip_on=True,
                        ha='center', va='bottom', alpha=0.9)
            handles['warning-time rings'] = ax.plot([], [], ls=':', color='#555')[0]
    if extent is not None:
        (x0, y0), (x1, y1) = extent
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_aspect('equal', adjustable='box' if extent is not None else 'datalim')
    ax.set_xlabel('east (m)'); ax.set_ylabel('north (m)')
    if grid:
        ax.grid(True, lw=0.4, alpha=0.4)
    if legend:
        ax.legend(list(handles.values()), list(handles.keys()), loc='lower left', fontsize=7, framealpha=0.85)
    return handles


def draw_tracks(ax, objects, trails=None, cameras=None, ellipse_sigmas=2.0, arrow_s=5.0, ray_m=80.0,
                show_quiet=False, label=True):
    """Tracks on the map: trail, n-sigma ellipse, velocity arrow (arrow_s seconds ahead), level badge.
    One-camera tracks: bearing ray from the camera (needs cameras)."""
    cams = {str(c.id): c for c in (cameras or [])}
    for o in objects:
        lvl = o.get('level')
        if lvl in QUIET_LEVELS and not show_quiet:
            continue
        col = id_colour(o['id']); lc = LEVEL_COLOUR.get(lvl, '#555555')
        quiet = lvl in QUIET_LEVELS
        if not o.get('range_observable', True) or o.get('pos') is None:
            px = o.get('pixels') or {str(k): v.get('pixel') for k, v in (o.get('per_camera') or {}).items()}
            for cid, p in px.items():
                if p is None or cid not in cams:
                    continue
                seg = bearing_ray(cams[cid], p, ray_m)
                ax.plot(seg[:, 0], seg[:, 1], color=col, lw=1.2, ls='-.', alpha=0.9, zorder=7)
                if label:
                    ax.text(*seg[1, :2], f"#{o['id']} {lvl or ''}\n(direction only)", fontsize=7, color=col)
                break
            continue
        p = np.asarray(o['pos'], float)
        if trails is not None and o['id'] in trails and len(trails[o['id']]):
            T = np.asarray(trails[o['id']])
            ax.plot(T[:, 0], T[:, 1], color=col, lw=1.4, alpha=0.8, zorder=6)
        if o.get('cov') is not None:
            E = cov_ellipse(np.asarray(o['cov'])[:2, :2], ellipse_sigmas) + p[:2]
            ax.fill(E[:, 0], E[:, 1], color=col, alpha=0.15, zorder=6)
        if o.get('vel') is not None and not quiet:
            v = np.asarray(o['vel'], float)[:2] * arrow_s
            ax.annotate('', p[:2] + v, p[:2], arrowprops=dict(arrowstyle='->', color=col, lw=1.4), zorder=8)
        ax.plot(*p[:2], marker='o', ms=8 if not quiet else 4, mfc=col if not quiet else '#aaaaaa',
                mec=lc, mew=2.2, zorder=9)
        if label and not quiet:
            alt = o.get('altitude_m'); spd = o.get('speed_mps')
            txt = f"#{o['id']} {lvl or ''}"
            if alt is not None and spd is not None:
                txt += f"\n{alt:.0f} m up, {spd:.1f} m/s"
            ax.annotate(txt, p[:2], xytext=(6, -10), textcoords='offset points', fontsize=7, zorder=10,
                        bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=lc, lw=1, alpha=0.85))


def draw_events(ax, events, positions, max_labels=6):
    """Event markers at the track position at event time. positions: dict track_id -> (x, y) or a callable
    (track_id, t) -> (x, y) | None."""
    shown = 0
    for e in events:
        m, lab = EVENT_MARK.get(e['type'], ('.', e['type']))
        p = positions(e['track_id'], e['t']) if callable(positions) else positions.get(e['track_id'])
        if p is None:
            continue
        ax.plot(p[0], p[1], marker=m, ms=10, mfc='none', mec='black', mew=1.5, zorder=11)
        if shown < max_labels:
            ax.annotate(f"{e['t']:.0f} s {lab}", p[:2], xytext=(6, 6), textcoords='offset points', fontsize=6.5,
                        color='#222', zorder=11)
            shown += 1


# ------------------------------------------------------------------------------------------------ 3D
def scene_3d(ax, cameras, zones=(), ground_z=0.0, objects=(), trails=None, frustum_m=15.0, display_top_m=40.0,
             extent=None, elev=28, azim=-60):
    """3D scene: ground plane, zones as prisms up to their height limit, camera frusta, tracks and trails.
    ax must be a 3D axes (fig.add_subplot(projection='3d'))."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    pts = [c.C for c in cameras]
    for z in zones:
        if not isinstance(z, WorldZone):
            continue
        fc, ec, _ = ZONE_STYLE.get(z.kind, ZONE_STYLE['restricted'])
        walls, bottom, top = zone_prism(z, ground_z, display_top_m)
        ax.add_collection3d(Poly3DCollection(walls + [top], facecolors=fc, edgecolors=ec, alpha=0.18, lw=0.8))
        ax.add_collection3d(Poly3DCollection([bottom], facecolors=fc, edgecolors=ec, alpha=0.35, lw=1.2))
        pts += list(top) + list(bottom)
        c = top.mean(0)
        ax.text(c[0], c[1], c[2] + 1, z.name, fontsize=7, color=ec)
    for c in cameras:
        corners = np.array([[0, 0], [c.w, 0], [c.w, c.h], [0, c.h]], float)
        D = c.ray(corners) * frustum_m + c.C
        for d in D:
            ax.plot(*np.vstack([c.C, d]).T, color='#08519c', lw=0.7, alpha=0.7)
        ax.plot(*np.vstack([D, D[:1]]).T, color='#08519c', lw=0.7, alpha=0.7)
        ax.scatter(*c.C, color='#08519c', marker='s', s=25)
        ax.text(*c.C, f' cam {c.id}', fontsize=7, color='#08519c')
        pts += list(D)
    for o in objects:
        if not o.get('range_observable', True) or o.get('pos') is None or o.get('level') in QUIET_LEVELS:
            continue
        p = np.asarray(o['pos'], float); col = id_colour(o['id'])
        lc = LEVEL_COLOUR.get(o.get('level'), '#555555')
        if trails is not None and len(trails.get(o['id'], [])):
            T = np.asarray(trails[o['id']])
            ax.plot(T[:, 0], T[:, 1], T[:, 2], color=col, lw=1.5)
            ax.plot(T[:, 0], T[:, 1], np.full(len(T), ground_z), color=col, lw=0.6, alpha=0.4, ls='--')  # shadow
        ax.plot([p[0], p[0]], [p[1], p[1]], [ground_z, p[2]], color=col, lw=0.6, ls=':')
        ax.scatter(*p, s=50, color=col, edgecolors=lc, linewidths=2, depthshade=False)
        ax.text(*p, f" #{o['id']} {o.get('level') or ''}", fontsize=7)
        pts.append(p)
    P = np.array(pts, float).reshape(-1, 3) if pts else np.zeros((1, 3))
    if extent is not None:
        (x0, y0), (x1, y1) = extent
    else:
        (x0, y0), (x1, y1) = P[:, :2].min(0) - 5, P[:, :2].max(0) + 5
    z1 = max(P[:, 2].max(), ground_z + 5)
    gx, gy = np.meshgrid([x0, x1], [y0, y1])
    ax.plot_surface(gx, gy, np.full_like(gx, ground_z), color='#c7e9c0', alpha=0.25, shade=False)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(ground_z, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, max(z1 - ground_z, 0.25 * max(x1 - x0, y1 - y0))))
    ax.set_xlabel('east (m)'); ax.set_ylabel('north (m)'); ax.set_zlabel('height (m)')
    ax.view_init(elev=elev, azim=azim)


# ------------------------------------------------------------------------------------------------ camera image
def camera_overlay(img_bgr, cam, zones=(), objects=(), ground_z=0.0, scale=1.0, distort=True, display_top_m=40.0):
    """Draw world zones (as prisms), image zones and tracks into a camera image (BGR, cv2). scale = shown / original
    pixels. With distort=True and cam.dist set, lines are bent with the lens model so they match raw frames."""
    import cv2
    from .views import _project_seg
    img = img_bgr.copy()
    K = cam.K if (distort and cam.dist is not None) else None
    dist = cam.dist if K is not None else None

    def bgr(hexs):
        h = hexs.lstrip('#'); return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))

    for z in zones:
        if isinstance(z, WorldZone):
            col = bgr(ZONE_STYLE.get(z.kind, ZONE_STYLE['restricted'])[1])
            walls, bottom, top = zone_prism(z, ground_z, display_top_m)
            segs = [(bottom[k], bottom[(k + 1) % len(bottom)]) for k in range(len(bottom))]
            segs += [(top[k], top[(k + 1) % len(top)]) for k in range(len(top))]
            segs += [(bottom[k], top[k]) for k in range(len(bottom))]
            for A, B in segs:
                for px in _project_seg(cam, A, B, K, dist):
                    cv2.polylines(img, [np.round(px * scale).astype(np.int32).reshape(-1, 1, 2)], False, col, 2,
                                  cv2.LINE_AA)
        elif isinstance(z, ImageZone) and str(z.camera) == str(cam.id):
            col = bgr(ZONE_STYLE['warning'][1])
            cv2.polylines(img, [np.round(np.asarray(z.polygon) * scale).astype(np.int32).reshape(-1, 1, 2)], True,
                          col, 2, cv2.LINE_AA)
            cv2.putText(img, z.name, tuple(np.round(np.asarray(z.polygon[0]) * scale).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    for o in objects:
        if o.get('level') in QUIET_LEVELS:
            continue
        px = (o.get('pixels') or {}).get(str(cam.id))
        if px is None:
            px = ((o.get('per_camera') or {}).get(cam.id) or {}).get('pixel')
        if px is None:
            continue
        px = np.asarray(px, float)
        if K is not None:
            Xn = cam.Kinv @ np.r_[px, 1.0]
            q, _ = cv2.projectPoints(Xn.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
            px = q.reshape(2)
        p = tuple(np.round(px * scale).astype(int))
        col = bgr(LEVEL_COLOUR.get(o.get('level'), '#7F7F7F'))
        cv2.circle(img, p, 14, col, 2, cv2.LINE_AA)
        cv2.putText(img, f"#{o['id']} {o.get('level') or ''}", (p[0] + 16, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, col, 1, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------------------------------------ replay
def _trails(run, t, tail_s):
    ids = {o['id'] for o in run.frames[run.index_at(t)][1]}
    return {i: run.trail(i, t, t - tail_s) for i in ids}


def dashboard(run, t, extent=None, tail_s=60.0, fig=None, eta_rings_s=(30, 60), ring_speed_mps=10.0, title=None,
              fov_range_m=60.0, max_event_labels=4, images_at=None, image_scale=None):
    """Map + 3D + event log of a recorded run at time t. Returns the Figure.
    images_at: optional callable t -> {camera id: BGR frame}; adds a row of camera views with zones and tracks
    drawn in (image_scale = shown / original pixels, default from the frame width)."""
    fig = fig or new_figure(14, 6.2)
    fig.clear()
    imgs = images_at(t) if images_at is not None else None
    if imgs:
        gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.15, 0.8], height_ratios=[1, 0.42], hspace=0.12)
    else:
        gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.15, 0.8], height_ratios=[1, 0.0001])
    axm = fig.add_subplot(gs[0, 0]); ax3 = fig.add_subplot(gs[0, 1], projection='3d'); axe = fig.add_subplot(gs[0, 2])
    k = run.index_at(t); tt, objs, _ = run.frames[k]
    tr = _trails(run, tt, tail_s)
    site_map(axm, run.cameras, run.zones, extent=extent, eta_rings_s=eta_rings_s, ring_speed_mps=ring_speed_mps,
             fov_range_m=fov_range_m)
    draw_tracks(axm, objs, tr, run.cameras)
    evs = run.events_until(tt)

    def pos_at(tid, te):
        j = run.index_at(te)
        for o in run.frames[j][1]:
            if o['id'] == tid and o.get('pos') is not None and o.get('range_observable', True):
                return np.asarray(o['pos'])[:2]
        return None
    draw_events(axm, [e for e in evs if e['type'] != 'track_lost'][-max_event_labels:], pos_at)
    if extent is not None:
        (x0, y0), (x1, y1) = extent; axm.set_xlim(x0, x1); axm.set_ylim(y0, y1)
    axm.set_title('site map (top-down)', fontsize=10)
    scene_3d(ax3, run.cameras, run.zones, run.ground_z, objs, tr, extent=extent)
    ax3.set_title('3D view', fontsize=10)
    axe.axis('off')
    axe.set_title('events (behaviour layer)', fontsize=10, loc='left')
    lines = [f"{e['t']:5.0f} s  #{e['track_id']}  {e['reason']}" for e in evs[-14:]]
    import textwrap
    wrapped = []
    for ln in lines:
        wrapped += textwrap.wrap(ln, 52, subsequent_indent='           ')
    axe.text(0, 1, '\n'.join(wrapped[-26:]) or '(none yet)', va='top', ha='left', fontsize=7.2, family='monospace',
             transform=axe.transAxes)
    why = [o for o in objs if o.get('why') and o.get('level') not in QUIET_LEVELS]
    if why:
        axe.text(0, 0.0, 'why: ' + '\n'.join(textwrap.wrap(why[0]['why'], 56))[:400], va='bottom', fontsize=7,
                 transform=axe.transAxes, color='#444')
    if imgs:
        import cv2
        sub = gs[1, :].subgridspec(1, len(imgs), wspace=0.03)
        cams = {c.id: c for c in run.cameras}
        for j, (cid, im) in enumerate(sorted(imgs.items(), key=lambda kv: str(kv[0]))):
            cam = cams.get(cid) or cams.get(int(cid))
            sc = image_scale or im.shape[1] / cam.w
            ov = camera_overlay(im, cam, run.zones, objs, run.ground_z, scale=sc)
            a = fig.add_subplot(sub[0, j]); a.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)); a.axis('off')
            a.set_title(f'camera {cid}', fontsize=8)
    fig.suptitle(title or f't = {tt:.1f} s', fontsize=11)
    return fig


def animate(run, path, fps=8, step_s=1.0, t0=None, t1=None, extent=None, dpi=80, **kw):
    """Render a recorded run as .gif (Pillow) or .mp4 (OpenCV). Returns the number of frames."""
    import cv2
    ts = [f[0] for f in run.frames]
    t0 = ts[0] if t0 is None else t0; t1 = ts[-1] if t1 is None else t1
    fig = new_figure(14, 8.5 if kw.get('images_at') else 6.2, dpi=dpi)
    frames = []
    for t in np.arange(t0, t1 + 1e-9, step_s):
        dashboard(run, t, extent=extent, fig=fig, **kw)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    path = str(path)
    if path.endswith('.gif'):
        from PIL import Image
        ims = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
        ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True)
    else:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
    return len(frames)


# ------------------------------------------------------------------------------------------------ detector internals
def detector_stages(det, frames_gray, scale=1.0):
    """Run a FusedDetector over a few grey frames and return the inner maps of the LAST frame:
    dict(image, motion, contrast, fused, threshold, candidates). Use it to show how a drone stands out:
    motion alone fires on leaves and cars, contrast alone on every dark speck, their geometric mean on both only."""
    from .detect import _cfar
    out = None
    for g in frames_gray:
        cand = det(g)
        out = cand
    d = det.diff.last_map; l = det.lcm.last_map; m = det.last_map
    thr = np.maximum(_cfar(m, det.k), 3.0) if m is not None and m.any() else None
    return dict(image=frames_gray[-1], motion=d, contrast=l, fused=m, threshold=thr,
                candidates=np.asarray(out) if out is not None else np.zeros((0, 3)))
