"""Example of the operator-side risk score and recommendations, built on the core's outputs.

This file is deliberately NOT part of the ``dronetrack`` package: which zones matter, how much and what to do
about it are site policy, set by the operator, not by the detector. It shows the contract an operator app can
use: a transparent additive score where every term is listed with its contribution, and a rule -> action table.

    from risk_contract import score, recommend
    s = score(obj, monitor.status().get(obj['id'], {}), zones_by_name)
    s['total'], s['terms']          # 0..100 and [(term, points, why), ...]
    recommend(s, obj)               # [(action, because), ...]
"""

LEVEL_POINTS = {'WATCH': 10, 'possible_drone': 25, 'DRONE_single': 35, 'DRONE': 40}
ZONE_WEIGHT = {'restricted': 1.0, 'asset': 0.8, 'warning': 0.4, 'ignore': 0.0}


def score(obj, status, zones):
    """obj: one Pipeline.objects() dict; status: BehaviourMonitor.status()[id]; zones: name -> WorldZone."""
    terms = []
    lvl = obj.get('level')
    if lvl in LEVEL_POINTS:
        terms.append(('level', LEVEL_POINTS[lvl], f'classified {lvl}'))
    for name in status.get('inside', {}):
        w = ZONE_WEIGHT.get(getattr(zones.get(name), 'kind', 'restricted'), 1.0)
        terms.append(('inside zone', round(35 * w), f'inside {name}'))
    for name, dwell in status.get('dwell_s', {}).items():
        if dwell >= 30:
            w = ZONE_WEIGHT.get(getattr(zones.get(name), 'kind', 'restricted'), 1.0)
            pts = round(min(dwell / 180.0, 1.0) * 20 * w)
            if pts:
                terms.append(('dwell', pts, f'{dwell:.0f} s at {name}'))
    for name in status.get('approaching', {}):
        w = ZONE_WEIGHT.get(getattr(zones.get(name), 'kind', 'restricted'), 1.0)
        terms.append(('approaching', round(20 * w), f'heading for {name}'))
    if obj.get('nuisance'):
        terms.append(('known nuisance', -40, f"physics says {obj['nuisance']}"))
    total = max(0, min(100, sum(p for _, p, _ in terms)))
    return dict(total=total, terms=terms)


RULES = [  # (minimum score, condition, action)
    (30, lambda s, o: True, 'record evidence (clips from every camera that sees it)'),
    (50, lambda s, o: True, 'notify the shift lead'),
    (70, lambda s, o: any(t == 'inside zone' for t, _, _ in s['terms']), 'warn staff in the zone'),
    (80, lambda s, o: o.get('level') in ('DRONE', 'DRONE_single'), 'contact police (operator decides)'),
]


def recommend(s, obj):
    out = []
    for lim, cond, action in RULES:
        if s['total'] >= lim and cond(s, obj):
            out.append((action, f"score {s['total']} >= {lim}: " + '; '.join(w for _, _, w in s['terms'])))
    return out


if __name__ == '__main__':
    from dronetrack.behaviour import WorldZone
    zones = {'fuel depot': WorldZone('fuel depot', [(0, 0), (1, 0), (1, 1)], kind='asset')}
    o = dict(id=1, level='DRONE')
    st = dict(inside={'fuel depot': True}, dwell_s={'fuel depot': 183.0}, approaching={})
    s = score(o, st, zones)
    print(s)
    for a, why in recommend(s, o):
        print('-', a, '|', why)
