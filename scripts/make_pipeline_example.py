"""The pipeline diagram filled with REAL inputs and outputs: one frame of the bundled ETH flight followed through every
stage. Writes docs/assets/pipeline_example.png.

    python scripts/make_pipeline_example.py [--t 10.0] [--cam 2]
"""
import argparse
import csv
import json
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'examples'))
import dronetrack as dt
from dronetrack import viz
from dronetrack.behaviour import BehaviourMonitor, BehaviourConfig, WorldZone
from dronetrack.features import FEATURE_NAMES_V3
from dronetrack.record import RunRecorder

ETH = ROOT / 'examples' / 'eth_clip'
LEVEL_Y = {'flying_object': 0, 'WATCH': 1, 'possible_drone': 2, 'DRONE': 3}


def collect(t_snap, cam_snap, op_t=None):
    d = json.load(open(ETH / 'cameras.json'))
    cams = [dt.Camera(c['id'], np.array(c['K']), np.array(c['R']), np.array(c['C']), c['width'], c['height'],
                      dist=c['dist']) for c in d['cameras']]
    gz = d['ground_z']
    pipe = dt.Pipeline(cams, ground_z=gz)
    pipe.detectors[cam_snap].keep_crops = True
    zones = [WorldZone('depot', [(-4, -34), (6, -34), (6, -24), (-4, -24)], max_altitude_m=30, near_m=6, kind='asset'),
             WorldZone('restricted', [(-8, -8), (4, -8), (4, 2), (-8, 2)], max_altitude_m=30, near_m=6)]
    mon = BehaviourMonitor(zones, BehaviourConfig(loiter_s=5, loiter_radius_m=4, approach_eta_s=10,
                                                  approach_min_mps=0.5))
    rec = RunRecorder(cams, zones, gz)
    caps = {c.id: cv2.VideoCapture(str(ETH / f'cam{c.id}.mp4')) for c in cams}
    rows = {c.id: list(csv.DictReader(open(ETH / f'cam{c.id}_frames.csv'))) for c in cams}
    truth = np.loadtxt(ETH / 'drone_truth.csv', delimiter=',', skiprows=1)
    snap, nxt, series, latest = None, 0.0, [], {}
    for t, i, k in sorted((float(r['t_s']), i, k) for i, rs in rows.items() for k, r in enumerate(rs)):
        ok, im = caps[i].read(); pipe.process(i, t, im); latest[i] = im
        if snap is None and i == cam_snap and t >= t_snap:
            det = pipe.detectors[i]; g = det.gen
            snap = dict(t=t, frame=im.copy(), motion=g.diff.last_map.copy(), contrast=g.lcm.last_map.copy(),
                        product=g.last_map.copy(), crops=dict(det.last_all), truth_px=(float(rows[i][k]['drone_x_px']),
                        float(rows[i][k]['drone_y_px'])), n_cand=det.last['n_candidates'], scale=det.s,
                        all_frames={c: v.copy() for c, v in latest.items()})
        if t >= nxt:
            nxt = t + 0.25
            if op_t is not None and t >= op_t and not pipe.feedback_log and series:
                pipe.feedback(series[-1][1], 'not_drone', t, note='operator thinks it is a bird')
            objs = pipe.objects(t); ev = mon.update(t, objs); rec.add(t, objs, ev)
            g = truth[np.argmin(abs(truth[:, 0] - t)), 1:]
            for o in objs:
                if o['range_observable'] and np.linalg.norm(np.array(o['pos']) - g) < 3:
                    series.append((t, o['id'], o['level'], o['evidence'], o['drone_probability'], o['why'],
                                   np.array(o['pos']), g))
            if snap is not None and 'objs' not in snap and t >= snap['t']:
                snap['objs'] = objs
    tid = series[-1][1]
    facts = pipe.alarm._facts.get(tid)
    return cams, gz, rec, snap, series, facts, tid, truth, pipe.feedback_log


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--t', type=float, default=10.0); ap.add_argument('--cam', type=int, default=2)
    ap.add_argument('--out', default=None)
    ap.add_argument('--operator', type=float, default=None,
                    help='version 2: the operator dismisses the drone at this time; adds an 11th panel')
    a = ap.parse_args()
    if a.out is None:
        a.out = str(ROOT / 'docs' / 'assets' / ('pipeline_example_v2.png' if a.operator else 'pipeline_example.png'))
    cams, gz, rec, S, series, facts, tid, truth, fblog = collect(a.t, a.cam, a.operator)
    if a.operator:
        series_all = series
        series = [r for r in series if r[0] < a.operator]   # panels 6-10 show the run before the decision
    import matplotlib
    from matplotlib.patches import FancyArrowPatch, Rectangle
    fig = viz.new_figure(20, 16.5 if a.operator else 12.5, dpi=100)
    fig.suptitle(f'One real frame through the pipeline: ETH flight, camera {a.cam} at t = {S["t"]:.1f} s, '
                 f'then the whole 15 s for the track-level stages' + (', with an operator decision' if a.operator else ''), fontsize=14, weight='bold', y=0.985)
    W, H = (0.172, 0.215) if a.operator else (0.172, 0.29)
    xs = [0.02 + k * 0.197 for k in range(5)]
    y1, y2 = (0.70, 0.355) if a.operator else (0.60, 0.145)
    axes = [[fig.add_axes([x, y1, W, H]) for x in xs], [fig.add_axes([x, y2, W, H]) for x in xs]]

    def head(ax, n, title, io, below=-0.03):
        ax.set_title(f'{n}. {title}', fontsize=11, weight='bold', loc='left')
        ax.text(0, below, io, transform=ax.transAxes, va='top', fontsize=8.2, color='#333', wrap=True)

    s = S['scale']; tx, ty = S['truth_px']; mx, my = tx * s, ty * s
    z = 22
    sl = (slice(max(int(my) - z, 0), int(my) + z), slice(max(int(mx) - z, 0), int(mx) + z))

    # 1 input frame
    ax = axes[0][0]
    small = cv2.resize(S['frame'], None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ax.imshow(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)); ax.axis('off')
    ax.add_patch(Rectangle((sl[1].start, sl[0].start), 2 * z, 2 * z, fill=False, ec='cyan', lw=1.5))
    ins = ax.inset_axes([0.64, 0.52, 0.34, 0.46]); ins.imshow(cv2.cvtColor(small[sl], cv2.COLOR_BGR2RGB),
                                                              interpolation='nearest'); ins.set_xticks([]); ins.set_yticks([])
    for sp in ins.spines.values(): sp.set_edgecolor('cyan')
    head(ax, 1, 'camera frame (input)', f'IN: 960x540 video frame, resized to 480 px.\nThe drone is ~3 px (cyan box, '
         f'zoom top right).')
    # 2-4 maps
    for ax, key, n, title, txt in [
        (axes[0][1], 'motion', 2, 'motion', 'change vs 2 and 4 frames ago.\nFires on the drone and on drifting cloud edges.'),
        (axes[0][2], 'contrast', 3, 'contrast', 'small dark / bright spots (top-hat).\nFires on the drone, tree tops, posts.'),
        (axes[0][3], 'product', 4, 'motion x contrast -> candidates', '')]:
        m = S[key]; ax.imshow(m, cmap='magma', vmax=np.percentile(m, 99.95)); ax.axis('off')
        ax.add_patch(Rectangle((sl[1].start, sl[0].start), 2 * z, 2 * z, fill=False, ec='cyan', lw=1.5))
        ins = ax.inset_axes([0.64, 0.52, 0.34, 0.46]); ins.imshow(m[sl], cmap='magma', interpolation='nearest')
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values(): sp.set_edgecolor('cyan')
        if key == 'product':
            P = S['crops']['pts'] * s
            ax.scatter(P[:, 0], P[:, 1], s=60, facecolors='none', edgecolors='#00e5ff', lw=1)
            txt = f'high only where both are.\nCFAR threshold -> {S["n_cand"]} candidates this frame (circles).'
        head(ax, n, title, txt)
    # 5 CNN crops
    ax = axes[0][4]; ax.axis('off')
    A = S['crops']; order = np.argsort(-A['p'])[:8]
    dists = np.hypot(A['pts'][:, 0] - tx, A['pts'][:, 1] - ty)
    for j, i in enumerate(order):
        sub = ax.inset_axes([(j % 4) * 0.25, 0.52 - (j // 4) * 0.5, 0.23, 0.42])
        sub.imshow(A['crops'][i, 0], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
        sub.set_xticks([]); sub.set_yticks([])
        isd = dists[i] < 8
        sub.set_title(f"{A['p'][i]:.2f}" + (' drone' if isd else ''), fontsize=8, color='#c00' if isd else '#333')
        for sp in sub.spines.values(): sp.set_edgecolor('#c00' if isd else '#999'); sp.set_linewidth(2 if isd else 0.6)
    kept = int((A['p'] >= 0.5).sum())
    head(ax, 5, 'tiny CNN', f'24x24 crop of frames t, t-2, t-4 per candidate -> score.\n{kept} of {len(A["p"])} kept '
         f'(score >= 0.5); highest scores shown\n(the drone can give several candidates; the tracker merges them).')

    # 6 3D tracking
    ax = axes[1][0]
    viz.site_map(ax, cams, [], fov_range_m=25, legend=False, eta_rings_s=())
    T = np.array([r[6] for r in series]); G = truth[:, 1:]
    ax.plot(G[:, 0], G[:, 1], color='#999', lw=3, alpha=0.5, label='GPS truth (RTK)')
    ax.plot(T[:, 0], T[:, 1], color='#d62728', lw=1.5, label=f'track #{tid}')
    err = np.median([np.linalg.norm(r[6] - r[7]) for r in series])
    ax.legend(fontsize=7, loc='lower left'); ax.set_xlim(-30, 25); ax.set_ylim(-45, 10)
    head(ax, 6, '3D tracking (all cameras)', f'IN: detections from 4 cameras, unsynchronised.\nOUT: one ID, '
         f'position, velocity, uncertainty.\nMedian error vs GPS here: {err:.2f} m.', below=-0.15)
    # 7 features
    ax = axes[1][1]
    if facts is not None:
        x = np.asarray(facts[0], float)
        pick = ['p_mean', 'flicker_peak_hz', 'straight', 'turn_mean', 'speed_med', 'size_med_px', 'bodylen_speed',
                'wiggle_per_step_0.4s', 'contrast_mean', 'duration']
        vals = [(n, x[FEATURE_NAMES_V3.index(n)]) for n in pick if n in FEATURE_NAMES_V3]
        ax.axis('off')
        ax.table(cellText=[[n, f'{v:.3g}'] for n, v in vals], colLabels=['feature (36 in total)', f'track #{tid}'],
                 loc='upper center', cellLoc='left', colWidths=[0.7, 0.3]).set_fontsize(8.5)
    head(ax, 7, 'track features', f'IN: each camera\'s history of the track.\nOUT: 36 numbers every 0.5 s (flight '
         f'style, size,\nflicker, CNN scores), camera {facts[2] if facts else "?"} shown.')
    # 8 evidence
    ax = axes[1][2]
    tt = [r[0] for r in series]; ev = [r[3] if r[3] is not None else np.nan for r in series]
    ax.plot(tt, ev, color='#d62728', lw=2)
    ax.axhline(np.log(9), ls='--', color='#F2C200'); ax.axhline(np.log(99), ls='--', color='#FF7F0E')
    ax.text(tt[0], np.log(9) + 0.15, 'WATCH 9:1', fontsize=8, color='#a08000')
    ax.text(tt[0], np.log(99) + 0.15, 'alarm 99:1', fontsize=8, color='#c05000')
    first = {}
    for r in series:
        first.setdefault(r[2], r[0])
    for lv, c in (('WATCH', '#F2C200'), ('possible_drone', '#FF7F0E'), ('DRONE', '#D62728')):
        if lv in first: ax.axvline(first[lv], color=c, lw=1); ax.text(first[lv], ax.get_ylim()[1] * 0.92, f' {lv}',
                                                                      rotation=90, fontsize=7.5, va='top', color=c)
    ax.set_xlabel('time (s)', fontsize=8); ax.set_ylabel('evidence S (log-odds)', fontsize=8); ax.tick_params(labelsize=7)
    head(ax, 8, 'classifier + evidence (SPRT)', 'IN: features every 0.5 s.\nOUT: summed log-odds; levels when it '
         'crosses 9:1 and 99:1\n(+ whole-track check for DRONE).', below=-0.15)
    # 9 output object
    ax = axes[1][3]; ax.axis('off')
    last = next(r for r in series if r[2] == 'DRONE') if any(r[2] == 'DRONE' for r in series) else series[-1]
    o = next(o for t_, objs, _ in rec.frames if abs(t_ - last[0]) < 1e-6 for o in objs if o['id'] == tid)
    card = [f"id: {o['id']}", f"level: {o['level']}", f"pos (m): {np.round(o['pos'], 1).tolist()}",
            f"altitude: {o['altitude_m']:.1f} m   speed: {o['speed_mps']:.1f} m/s",
            f"pos_sigma: {o['pos_sigma_m']:.2f} m", f"drone_probability: {o['drone_probability']:.2f}",
            f"evidence: {o['evidence']:.2f}", 'why:'] + textwrap.wrap(o['why'], 46)[:6]
    ax.text(0, 0.98, '\n'.join(card), va='top', family='monospace', fontsize=7.8, transform=ax.transAxes,
            bbox=dict(boxstyle='round', fc='#fff5f5', ec='#D62728'))
    head(ax, 9, f'output at t = {last[0]:.1f} s', 'OUT: one dict per track from Pipeline.objects():\n'
         'level + plain-language reason + numbers.')
    # 10 behaviour
    ax = axes[1][4]
    viz.site_map(ax, cams, rec.zones, fov_range_m=25, legend=False, eta_rings_s=())
    ax.plot(T[:, 0], T[:, 1], color='#d62728', lw=1.5)
    evs = [e for e in rec.events_until(99) if e['track_id'] == tid]
    for e in evs:
        p = next((np.asarray(o['pos'])[:2] for t_, objs, _ in rec.frames if abs(t_ - e['t']) < 0.13
                  for o in objs if o['id'] == tid and o.get('pos') is not None), None)
        if p is not None:
            m, lab = viz.EVENT_MARK.get(e['type'], ('.', e['type']))
            ax.plot(*p, marker=m, ms=9, mfc='none', mec='k')
            ax.annotate(f"{e['t']:.0f}s {lab}", p, xytext=(5, 3), textcoords='offset points', fontsize=7)
    ax.set_xlim(-30, 25); ax.set_ylim(-45, 10)
    head(ax, 10, 'zones and events (optional)', 'IN: tracks + zones. OUT: events, e.g.\n' +
         '; '.join(f"{e['t']:.1f} s {e['type']}" for e in evs[:5]), below=-0.15)

    # arrows between panels
    for row, y in ((0, y1 + H / 2), (1, y2 + H / 2)):
        for k in range(4):
            fig.patches.append(FancyArrowPatch((xs[k] + W + 0.002, y), (xs[k + 1] - 0.004, y), transform=fig.transFigure,
                                               arrowstyle='-|>', mutation_scale=18, color='#555', lw=1.5))
    from matplotlib.lines import Line2D
    yl = 0.615 if a.operator else 0.505
    fig.lines.append(Line2D([xs[4] + W / 2, xs[4] + W / 2, xs[0] + W / 2], [y1 - 0.045, yl, yl], transform=fig.transFigure,
                            color='#555', lw=1.5))
    fig.patches.append(FancyArrowPatch((xs[0] + W / 2, yl), (xs[0] + W / 2, y2 + H + 0.035), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=18, color='#555', lw=1.5))
    fig.text(0.5, yl + 0.006, 'detections from all 4 cameras, every frame', ha='center', fontsize=9, color='#555')
    fig.text(0.02, 0.012, 'Data: ETH multi-camera drone dataset (Li et al., 2020), dataset 2 test half, CC BY-NC-SA 4.0. '
             'Generated by scripts/make_pipeline_example.py.', fontsize=7.5, color='#666')
    if a.operator:
        ax = fig.add_axes([0.06, 0.06, 0.62, 0.17])
        LV = {'dismissed': -1, 'flying_object': 0, 'WATCH': 1, 'possible_drone': 2, 'DRONE': 3}
        tt = [r[0] for r in series_all]; lv = [LV.get(r[2], 0) for r in series_all]
        ax.step(tt, lv, where='post', color='#d62728', lw=2)
        ax.set_yticks(list(LV.values())); ax.set_yticklabels(list(LV.keys()), fontsize=8)
        t_op = fblog[0]['t'] if fblog else a.operator
        ax.axvline(t_op, color='#BA7517', lw=2); ax.set_xlabel('time (s)', fontsize=8); ax.tick_params(labelsize=7)
        ax.text(t_op - 0.08, 0.6, 'operator:\n"not a drone"', color='#854F0B', fontsize=8, va='top', ha='right')
        ax.set_ylim(-1.5, 3.5); ax.grid(True, axis='y', lw=0.4, alpha=0.5)
        ax.set_title('11. operator in the loop (optional)', fontsize=11, weight='bold', loc='left')
        after = next((r for r in series_all if r[2] == 'dismissed'), series_all[-1])
        e = fblog[0] if fblog else {}
        box = ['IN: the operator\'s decision on track #%d at %.1f s' % (e.get('track_id', tid), e.get('t', a.operator)),
               '    ("%s")' % e.get('note', ''), '',
               'OUT: level "dismissed", with the reason:'] + textwrap.wrap(after[5], 62)[:3] + ['',
               'The decision is fed back as evidence: the alarm returns', 'only after 10 s AND new evidence of 99:1.',
               'Logged with level %s, evidence %.1f and %d features' % (e.get('level'), e.get('evidence') or 0,
                                                                         len(e.get('features') or [])),
               '-> audit trail and labels for retraining.']
        fig.text(0.71, 0.235, '\n'.join(box), va='top', family='monospace', fontsize=8.2,
                 bbox=dict(boxstyle='round', fc='#FAEEDA', ec='#BA7517'))
    fig.savefig(a.out, dpi=100)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
